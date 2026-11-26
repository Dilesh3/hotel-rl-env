import zlib

from hotel_rl_env.rng import stable_hash, stream


def test_stream_deterministic():
    a = stream(1, "demand", 3).random(5)
    b = stream(1, "demand", 3).random(5)
    c = stream(1, "demand", 4).random(5)
    assert (a == b).all()
    assert not (a == c).all()
    assert stable_hash("x") == zlib.crc32(b"'x'")
