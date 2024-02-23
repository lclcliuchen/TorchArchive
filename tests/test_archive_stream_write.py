import io

import pytest
import torch

from tensorizer import ArchiveError, ArchiveReader, ArchiveWriter


def test_append_two_independent_archives_and_read_their_relative_offsets(
    tmp_path,
):
    target = io.BytesIO(b"existing container data")
    target.seek(0, io.SEEK_END)
    offset = target.tell()
    values = {
        "weight": torch.arange(45, dtype=torch.float32),
        "scalar": torch.tensor(5),
    }
    metadata = {"": {"version": 2}}
    path = tmp_path / "standalone.tza"
    for output in (
        ArchiveWriter.append_to(
            target, compression="zlib", state_metadata=metadata
        ),
        ArchiveWriter(path, compression="zlib", state_metadata=metadata),
    ):
        with output:
            for name, value in values.items():
                output.add(name, value)
    end = target.tell()
    assert target.getvalue()[offset:end] == path.read_bytes()
    with ArchiveWriter.append_to(target) as later:
        later.add("weight", values["weight"] + 2)
    finish = target.tell()
    assert not target.closed
    with ArchiveReader.from_file(
        target, offset=end, length=finish - end
    ) as reader:
        assert reader["weight"].equal(values["weight"] + 2)
    assert target.tell() == finish
    with ArchiveReader.from_file(
        target, offset=offset, length=end - offset
    ) as reader:
        assert reader.state_metadata == metadata
        assert all(reader[name].equal(value) for name, value in values.items())
    assert (
        target.tell() == finish
        and target.getvalue()[:offset] == b"existing container data"
    )


def test_append_rolls_back_a_partial_device_write_and_leaves_the_file_reusable():
    class ShortWriter(io.BytesIO):
        shorten_next = False

        def write(self, data):
            if self.shorten_next:
                self.shorten_next = False
                data = data[: len(data) // 2]
            return super().write(data)

    prefix = b"retained prefix"
    file = ShortWriter(prefix)
    file.seek(0, io.SEEK_END)
    expected = torch.arange(30, dtype=torch.int16)
    with pytest.raises(OSError, match="Short write"):
        with ArchiveWriter.append_to(file) as writer:
            file.shorten_next = True
            writer.add("data", expected)
    assert file.getvalue() == prefix and file.tell() == len(prefix)
    with ArchiveWriter.append_to(file) as writer:
        writer.add("data", expected)
    with ArchiveReader.from_file(file, offset=len(prefix)) as reader:
        assert reader["data"].equal(expected)


def test_append_preserves_existing_data_when_cursor_is_invalid_or_body_is_short():
    prefix = b"preceding archive"
    file = io.BytesIO(prefix)
    file.seek(4)
    with pytest.raises(ValueError, match="positioned at the end"):
        ArchiveWriter.append_to(file)
    assert file.getvalue() == prefix and file.tell() == 4
    file.seek(0, io.SEEK_END)
    with ArchiveWriter.append_to(file) as writer:
        with pytest.raises(ArchiveError, match="declared size"):
            writer.add_bytes("short", "uint8", (5,), (b"one",))
    assert file.getvalue() == prefix and file.tell() == len(prefix)
    with pytest.raises(TypeError, match="binary file"):
        ArchiveWriter.append_to(io.StringIO("text"))


def test_append_rolls_back_when_the_caller_leaves_before_commit():
    prefix = b"existing bytes"
    file = io.BytesIO(prefix)
    file.seek(0, io.SEEK_END)
    with pytest.raises(RuntimeError, match="stop appending"):
        with ArchiveWriter.append_to(file) as writer:
            writer.add("discard", torch.ones(7))
            raise RuntimeError("stop appending")
    assert not file.closed
    assert file.getvalue() == prefix and file.tell() == len(prefix)


def test_append_and_read_an_encrypted_archive_inside_a_binary_file():
    pytest.importorskip("cryptography")
    prefix = b"outer header"
    file = io.BytesIO(prefix)
    file.seek(0, io.SEEK_END)
    key = bytes(range(32))
    weights = torch.tensor([2.5, 7, -4.75], dtype=torch.bfloat16)
    with ArchiveWriter.append_to(file, encryption_key=key) as writer:
        writer.add("weight", weights)
    length = file.tell() - len(prefix)
    file.write(b"outer footer")
    with ArchiveReader.from_file(
        file, offset=len(prefix), length=length, encryption_key=key
    ) as reader:
        assert reader["weight"].equal(weights)
    assert file.tell() == len(prefix) + length + len(b"outer footer")
