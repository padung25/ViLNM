# Vendored CLIP backbone (IRRA)

Source: https://github.com/anosorae/IRRA at commit `cfc23785545ead82dee2749fa0fc0ad948c96430` (MIT, see `LICENSE_IRRA`;
`clip_model.py` is itself adapted from OpenAI CLIP, MIT).

| File here | Source path | SHA256 upstream | SHA256 here |
|---|---|---|---|
| `clip_model.py` | `model/clip_model.py` | `bd90e449e0dbaffd857c25bb9bf7ba0d1c95734db04935604e926ca7ea1dcba1` | `b7bd87a22e54590524e6235cd9519fd760fa6799d1402ad6ac4266a493693850` |
| `simple_tokenizer.py` | `utils/simple_tokenizer.py` | `19b06ade7532bcff961c4b90590197fcac0d466f08d0b6b801d3d19a36568d67` | `d744237fdeda175516b448f0ecc6e5a230479a487ee0444cee84eb609a0e7963` |
| `bpe_simple_vocab_16e6.txt.gz` | `data/bpe_simple_vocab_16e6.txt.gz` | `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a` | unchanged |

Local modifications (the only two changed lines):

```diff
--- utils/simple_tokenizer.py
-    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/bpe_simple_vocab_16e6.txt.gz")
+    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")
--- model/clip_model.py
-logger = logging.getLogger("IRRA.model")
+logger = logging.getLogger("vilnm.clip")
```

Everything else (precision handling, strict pretrained-load verification) lives in `model/backbone.py`, not in these files.

Tokenizer convention: IRRA removes the last BPE merge entry and appends `<|mask|>` so the vocabulary keeps 49408 ids:
`<|mask|>` = 49405, `<|startoftext|>` = 49406, `<|endoftext|>` = 49407. Id 49405 therefore replaces one entry of the
original CLIP vocabulary; the mask embedding is the pretrained embedding of that replaced entry, not a token CLIP was
pre-trained to use as a mask.
