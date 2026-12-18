from kesme.normalize import normalize, tr_lower, tr_upper


def test_turkish_case():
    assert tr_lower("IŞIK İzmir") == "ışık izmir"
    assert tr_upper("istanbul ılık") == "İSTANBUL ILIK"
    assert len(tr_lower("İ")) == 1  # str.lower gives 2 code points


def test_apostrophe_lookalikes_between_letters_only():
    assert normalize("Ankara’da") == "Ankara'da"
    assert normalize("‘Gönül Sultanları’") == "‘Gönül Sultanları’"


def test_invisible_and_nfc_and_broken_i():
    assert normalize("kita​p") == "kitap"
    assert normalize("şeker") == "şeker"  # decomposed ş -> NFC
    assert normalize("i̇stanbul") == "istanbul"


def test_whitespace():
    assert normalize("a  \r\nb\n\n\n\nc\n") == "a\nb\n\nc"
