"""Download the held-out evaluation corpus: FineWeb-2 ``tur_Latn`` test split (~53 MB, ODC-By 1.0).

pip install "kesme[hub]" && python bench/fetch_corpus.py
"""

from huggingface_hub import hf_hub_download

path = hf_hub_download("HuggingFaceFW/fineweb-2", "data/tur_Latn/test/000_00000.parquet", repo_type="dataset")
print(path)
