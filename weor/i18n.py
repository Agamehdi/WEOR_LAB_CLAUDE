"""Label helper. The interface is English only; T() keeps the English half of a (short, English) pair."""


def T(_, en):
    return en


def lang():
    return "en"


def set_lang(_):
    pass
