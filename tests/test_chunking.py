from rag.chunking import ARTICLE_RE, article_label, chunk_by_article, chunk_fixed, window


def test_article_regex_handles_statute_styles():
    text = "Madde 1 – a\nMADDE 32/A- b\nGEÇİCİ MADDE 1- c\nEk Madde 2 – d\nbu madde 5 değil"
    labels = [article_label(m) for m in ARTICLE_RE.finditer(text)]
    assert labels == ["1", "32/A", "Geçici 1", "Ek 2"]


def test_article_regex_survives_line_break_and_nbsp():
    # Exactly how mevzuat.gov.tr renders KDV md. 1: the number is on the next line.
    text = "Verginin konusunu teşkil eden işlemler:\n\nMadde\n1 – Türkiye'de\nMADDE\u00a012- (1) x"
    labels = [article_label(m) for m in ARTICLE_RE.finditer(text)]
    assert labels == ["1", "12"]


def test_one_chunk_per_article_with_title_pulled_in(pages):
    chunks = chunk_by_article(pages, max_chars=5000, overlap=0)
    by_article = {(c.source, c.article): c for c in chunks if c.article}
    assert set(by_article) >= {("KDV", "1"), ("KDV", "2"), ("KDV", "30"), ("KVK", "12"), ("KVK", "32/A")}
    # The heading line above "Madde 30 –" belongs to article 30, not to article 2.
    assert by_article[("KDV", "30")].text.startswith("İndirilemeyecek katma değer vergisi")
    assert "İndirilemeyecek" not in by_article[("KDV", "2")].text


def test_chunks_carry_page_numbers(pages):
    chunks = chunk_by_article(pages, max_chars=5000, overlap=0)
    kdv30 = next(c for c in chunks if c.source == "KDV" and c.article == "30")
    assert kdv30.page == 2
    assert kdv30.citation() == "KDV md. 30, s. 2"


def test_long_article_is_windowed_with_overlap():
    text = " ".join(f"kelime{i}" for i in range(400))
    pieces = window(text, size=300, overlap=60)
    assert len(pieces) > 5
    assert all(len(p) <= 300 for _, p in pieces)
    first_end = pieces[0][1].split()[-1]
    assert first_end in pieces[1][1]  # overlap keeps context across the cut


def test_fixed_chunks_know_which_articles_they_overlap(pages):
    chunks = chunk_fixed(pages, size=200, overlap=20)
    assert any(len(c.articles) >= 2 for c in chunks)  # a fixed window can straddle two articles
    assert any("30" in c.articles for c in chunks if c.source == "KDV")
