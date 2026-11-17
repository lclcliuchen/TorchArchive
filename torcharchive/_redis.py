"""Conditional reads and atomic publication of chunked Redis archives."""

import hashlib
import os
import re
import secrets
import stat
import struct
from contextlib import suppress
from urllib.parse import unquote, urlsplit

from ._ranges import (
    DEFAULT_RANGE_TIMEOUT,
    MAX_RANGE_BYTES,
    RangeFile,
    check_timeout,
)
from .format import MAX_OFFSET, ArchiveError, IntegrityError

_BLOCK_BYTES = 256 << 10
_BLOCKS_PER_STAGE = MAX_RANGE_BYTES // _BLOCK_BYTES
_STAGING_TTL = 1800
_HEADER = struct.Struct(">4sQ16s")
_MAGIC = b"TZR1"
_BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_FIELD = "manifest"

_READ_BLOCKS = """
if redis.call('HGET', KEYS[1], 'manifest') ~= ARGV[1] then
    return false
end
local block_bytes = tonumber(ARGV[2])
local offset = tonumber(ARGV[3])
local remaining = tonumber(ARGV[4])
local last_block_bytes = tonumber(ARGV[5])
local blocks = redis.call('HMGET', KEYS[1], unpack(ARGV, 6))
local parts = {}
for index, block in ipairs(blocks) do
    local size = index == #blocks and last_block_bytes or block_bytes
    if type(block) ~= 'string' or #block ~= size then
        return {}
    end
    local width = math.min(remaining, size - offset)
    parts[index] = string.sub(block, offset + 1, offset + width)
    remaining = remaining - width
    offset = 0
end
return parts
"""

_PUBLISH = """
if redis.call('HGET', KEYS[1], 'manifest') ~= ARGV[1]
   or redis.call('HLEN', KEYS[1]) ~= tonumber(ARGV[2]) then
    return -1
end
if ARGV[3] == '0' and redis.call('EXISTS', KEYS[2]) == 1 then
    return 0
end
redis.call('PERSIST', KEYS[1])
redis.call('RENAME', KEYS[1], KEYS[2])
return 1
"""


def _location(uri):
    if (
        not isinstance(uri, str)
        or any(not 33 <= ord(char) <= 126 for char in uri)
        or "#" in uri
        or "?" in uri
        or _BAD_ESCAPE.search(uri)
    ):
        raise ValueError("Expected a percent-encoded Redis archive URI")
    try:
        parsed = urlsplit(uri)
        database, _, name = parsed.path[1:].partition("/")
        if not re.fullmatch(r"[0-9]{1,10}", database, re.ASCII):
            raise ValueError
        index = int(database)
        if index > 2**31 - 1:
            raise ValueError
        name = unquote(name, errors="strict")
        username = (
            None
            if parsed.username is None
            else unquote(parsed.username, errors="strict")
        )
        password = (
            None
            if parsed.password is None
            else unquote(parsed.password, errors="strict")
        )
        port = 6379 if parsed.port is None else parsed.port
        if (
            parsed.scheme not in {"redis", "rediss"}
            or not parsed.hostname
            or not 0 < port <= 65535
            or not name
            or any(ord(char) < 32 for char in name)
        ):
            raise ValueError
    except ValueError:
        raise ValueError(
            "Expected redis[s]://host:port/database/archive"
        ) from None

    # Keep temporary and public keys in the same Redis hash slot.
    slot = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return f"torcharchive:{{{slot}}}:archive", {
        "host": parsed.hostname,
        "port": port,
        "db": index,
        "username": username,
        "password": password,
        "ssl": parsed.scheme == "rediss",
        "decode_responses": False,
    }


def _redis_client(**options):
    from redis import Redis

    if options["ssl"]:
        options.update(ssl_cert_reqs="required", ssl_check_hostname=True)
    return Redis(**options)


class _Store:
    def __init__(self, uri, timeout, client):
        self.key, options = _location(uri)
        check_timeout(timeout, "Redis")
        try:
            from redis.exceptions import RedisError
        except ModuleNotFoundError as error:
            if error.name != "redis":
                raise
            raise ArchiveError(
                "Redis transport requires the torcharchive[redis] extra"
            ) from None
        self.error = RedisError
        self._owned = client is None
        try:
            self.client = (
                _redis_client(
                    **options,
                    socket_connect_timeout=timeout,
                    socket_timeout=timeout,
                )
                if client is None
                else client
            )
        except RedisError:
            raise ArchiveError("Redis client initialization failed") from None

    def call(self, method, *args):
        try:
            return getattr(self.client, method)(*args)
        except (self.error, UnicodeError) as error:
            raise ArchiveError(
                f"Redis {method} operation failed ({type(error).__name__})"
            ) from None

    def stage_fields(self, key, fields):
        try:
            with self.client.pipeline(transaction=True) as pipeline:
                pipeline.hset(key, mapping=fields)
                pipeline.expire(key, _STAGING_TTL)
                pipeline.execute()
        except self.error as error:
            raise ArchiveError(
                f"Redis staging operation failed ({type(error).__name__})"
            ) from None

    def close(self):
        if self._owned:
            with suppress(self.error):
                self.client.close()


class _RedisRangeFile(RangeFile):
    def __init__(self, store, key, *, close_store):
        self._store, self._key, self._close_store = store, key, close_store
        self._manifest = store.call("hget", key, _FIELD)
        if self._manifest is None:
            raise ArchiveError("Redis archive does not exist")
        if (
            type(self._manifest) is not bytes
            or len(self._manifest) != _HEADER.size
        ):
            raise ArchiveError("Invalid Redis archive manifest")
        magic, size, _ = _HEADER.unpack(self._manifest)
        if magic != _MAGIC or not 0 < size <= MAX_OFFSET:
            raise ArchiveError("Invalid Redis archive manifest")
        super().__init__(size)

    def fork(self):
        """Reuse the captured manifest on an independent read cursor."""
        self._check_open()
        reader = _RedisRangeFile.__new__(_RedisRangeFile)
        RangeFile.__init__(reader, self._size)
        reader._store = self._store
        reader._key = self._key
        reader._manifest = self._manifest
        reader._close_store = False
        return reader

    def _read_range(self, start, end):
        first, last = start // _BLOCK_BYTES, end // _BLOCK_BYTES
        fields = [f"b:{index}" for index in range(first, last + 1)]
        values = self._store.call(
            "eval",
            _READ_BLOCKS,
            1,
            self._key,
            self._manifest,
            _BLOCK_BYTES,
            start % _BLOCK_BYTES,
            end - start + 1,
            min(_BLOCK_BYTES, self._size - last * _BLOCK_BYTES),
            *fields,
        )
        if values is None:
            raise IntegrityError("Redis archive changed since it was opened")
        if not isinstance(values, list):
            raise ArchiveError("Invalid Redis archive block response")
        if not values:
            raise IntegrityError("Missing or truncated Redis archive block")
        if len(values) != len(fields):
            raise ArchiveError("Invalid Redis archive block response")
        for index, data in enumerate(values, first):
            begin = max(start, index * _BLOCK_BYTES)
            stop = min(end + 1, (index + 1) * _BLOCK_BYTES)
            if type(data) is not bytes or len(data) != stop - begin:
                raise IntegrityError("Missing or truncated Redis archive range")
        return b"".join(values)

    def close(self):
        if not self.closed:
            super().close()
            if self._close_store:
                self._store.close()


def open_redis_archive(uri, *, timeout=DEFAULT_RANGE_TIMEOUT, client=None):
    store = _Store(uri, timeout, client)
    try:
        return _RedisRangeFile(store, store.key, close_store=True)
    except BaseException:
        store.close()
        raise


def put_verified_redis_archive(
    source, uri, verify, *, overwrite, timeout, client
):
    info = os.fstat(source.fileno())
    size = info.st_size
    if not stat.S_ISREG(info.st_mode) or not 0 < size <= MAX_OFFSET:
        raise ArchiveError(
            "Redis archive publication requires a nonempty regular file"
        )
    store = _Store(uri, timeout, client)
    revision = secrets.token_bytes(16)
    manifest = _HEADER.pack(_MAGIC, size, revision)
    staging = f"{store.key}:staging:{revision.hex()}"
    blocks = (size + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    try:
        store.stage_fields(staging, {_FIELD: manifest})
        for start in range(0, blocks, _BLOCKS_PER_STAGE):
            fields = {}
            for index in range(start, min(blocks, start + _BLOCKS_PER_STAGE)):
                length = min(_BLOCK_BYTES, size - index * _BLOCK_BYTES)
                block = source.read(length)
                if len(block) != length:
                    raise IntegrityError(
                        "Source archive was truncated while staging"
                    )
                fields[f"b:{index}"] = block
            store.stage_fields(staging, fields)
        if source.read(1):
            raise IntegrityError("Source archive grew while staging")

        stream = _RedisRangeFile(store, staging, close_store=False)
        try:
            verify(stream)
        finally:
            stream.close()

        try:
            result = store.client.eval(
                _PUBLISH,
                2,
                staging,
                store.key,
                manifest,
                blocks + 1,
                int(overwrite),
            )
        except store.error:
            result = None
        if result == 1:
            return
        if result == 0:
            raise ArchiveError(
                "Redis archive already exists. Use overwrite to replace it"
            )
        # A disconnected or retried publish may already have moved the verified hash.
        try:
            published = store.client.hget(store.key, _FIELD)
        except (store.error, UnicodeError):
            published = None
        if published == manifest:
            return
        if result == -1:
            raise IntegrityError(
                "Verified Redis staging archive is no longer available"
            )
        raise ArchiveError(
            "Redis archive publication outcome could not be confirmed"
        )
    finally:
        with suppress(store.error):
            store.client.unlink(staging)
        store.close()
