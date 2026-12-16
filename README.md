# Arabic Name Segmentation

Split Arabic names written in Latin letters **without spaces** into properly capitalised names, with a tiny
character-level model that runs on any CPU in under a millisecond per name.

```
mohamedalihassan        →  Mohamed Ali Hassan
abdelrahmanmostafaradwan →  Abdelrahman Mostafa Radwan
```

Useful for cleaning form entries, CRM and HR databases, bank or exam records where names were typed without spaces.

![Demo](docs/screenshots/demo.png)

## Results

Exact-match accuracy (the whole name must be right). The evaluation is **leak-free**: 58 names are removed from
training entirely, so "unseen" really means names the model never saw.

| Test set | Dictionary baseline | **This model** |
|---|---|---|
| Seen names (600) | 99.7% | **100%** |
| Names never seen in training (600) | 0% | **97.8%** |
| Unseen 4-part names (300) | 0% | **91.0%** |
| Speed on CPU | – | **about 0.5 ms per name** |

- *Dictionary baseline*: splits with the longest known names, like a simple rule-based tool; it fails on any new name.
- A fine-tuned **T5-small** (60 M parameters) was also tried: 98% on seen names but only 47% on unseen names, 4% on
  4-part names and ~50 ms per name, so it was dropped for this much smaller model.

## How it works

- **Model:** a 2-layer bidirectional LSTM over characters (0.56 M parameters, 2.3 MB). For each letter it predicts
  "a new name starts here". It can only insert spaces and capitals, so it never changes the spelling.
- **Training data:** the project's 20k name dataset (with noisy spellings such as *Mahmoooud*), plus synthetic
  2- to 5-part names built from ~15k given names: a public-domain (CC0) name list
  ([takiuddinahmed/muslim-names-dataset](https://huggingface.co/datasets/takiuddinahmed/muslim-names-dataset))
  and common Egyptian spelling variants.
- **Training time:** about 20 minutes on a laptop CPU (12 epochs, ~98k names).

## Quick start

```bash
pip install -r requirements.txt
cd segmenter
python app.py ../models/name_segmenter.pt ../arabic_name_segmentation_dataset_20k_modified.csv   # web demo on http://127.0.0.1:7860

# retrain from scratch (~20 min on CPU)
python char_tagger.py train ../arabic_name_segmentation_dataset_20k_modified.csv ../models/name_segmenter.pt ../data_ext/muslim_names_cc0.csv release
```

Use it from Python:

```python
import torch
from char_tagger import Tagger, segment

model = Tagger(); model.load_state_dict(torch.load("../models/name_segmenter.pt")); model.eval()
print(segment(model, ["mohamedalihassan", "fatmaahmedsaid"]))   # ['Mohamed Ali Hassan', 'Fatma Ahmed Said']
```

Reproduce the evaluation: `python char_tagger.py train <csv> eval_model.pt <cc0_csv>` (held-out names excluded),
then `python char_tagger.py eval <csv> eval_model.pt`.

## Files

| Path | What |
|---|---|
| `segmenter/data.py` | leak-free split by name, 4-part test set |
| `segmenter/augment.py`, `segmenter/lexicon.py` | mixed-length and bigger-vocabulary synthetic data |
| `segmenter/char_tagger.py` | model, training, evaluation |
| `segmenter/baseline.py` | dictionary baseline |
| `segmenter/app.py` | Gradio web demo |
| `models/name_segmenter.pt` | trained model (2.3 MB) |
| `data_ext/muslim_names_cc0.csv` | public-domain (CC0) name list used for training |
| `Name_Sepration_Seq_to_Seq.ipynb` | the original T5 notebook (first version of the project) |

## Limits

- Names must be Latin letters a–z; digits and symbols are removed in the demo.
- Rare names that look like two shorter names (e.g. *Faisal* vs. *Fai Sal*) can still be split wrongly when the
  name is not in the vocabulary.
- Prototype: tested on synthetic and dataset names, not on a real customer database.
