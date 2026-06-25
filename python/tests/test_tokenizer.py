from ganglion_train.tokenizer import tokenize


def test_lowercases_and_splits_on_non_alnum():
    assert tokenize("Hello, World! REST-API") == ["hello", "world", "rest", "api"]


def test_drops_single_char_tokens():
    assert tokenize("a I/O is ok") == ["is", "ok"]


def test_keeps_alphanumeric():
    assert tokenize("PV = nRT v2") == ["pv", "nrt", "v2"]


def test_empty():
    assert tokenize("   ?!  ") == []
