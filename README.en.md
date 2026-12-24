# DeepFake Algorithms — Model-Free Mathematical Detection (`v1.4.0`)

[Türkçe README](README.md) · [Changelog](CHANGELOG.md) · [PAD Engine Guide](pad-engine/README.md)

A reproducible, explainable, open-source Python library for **Presentation Attack Detection (PAD)** and **layered deepfake filtering** without any trained model in the core. Every decision traces back to explicit physical/statistical measurements and a versioned calibration profile (`thresholds.json`).

---

## Architecture

```mermaid
flowchart LR
    A["Image / Video"] --> B["io_utils<br/>(face & frame extraction)"]
    B --> C{"Model-Free Core<br/>15 Analysis Channels"}
    C --> D["PAD Engine<br/>(11 channels)"]
    C --> E["Deepfake Filter<br/>(5 layers, 8 channels)"]
    D --> F["Versioned Profile<br/>(thresholds.json)"]
    E --> F
    F --> G["PadReport.to_contract()<br/>risk · decision · evidence · heatmap"]
    G --> H{"Optional EscalationPolicy"}
    H -- "review / suspicious" --> I["ExternalVerifier<br/>(plugin protocol)"]
    H -- "accept / reject" --> J["CLI · FastAPI REST · Web Demo"]
    I --> J
```

### Five-Layer Deepfake Filter
1. **FFT (`genai_spektrum`, `moire`)** — 2× upsampling lattice excess (`{0, ±1/4, ±1/2}` minus `{±1/8, ±3/8}` JPEG comb) and screen pixel grid moiré.
2. **DCT (`dct_jpeg`)** — 8×8 quantization grid, double-JPEG, and regional compression inconsistency.
3. **Residual (`residual`, `sensor_izi`)** — `R = I − G_σ*I` moments, gradient orientation entropy, and face-vs-background CFA/demosaic contrast (absence alone is never scored).
4. **Wavelet (`wavelet`)** — Haar LL/LH/HL/HH sub-bands, cross-scale decay, and directional asymmetry.
5. **Integrity (`harman_siniri`, `zamansal_genai`)** — Spectral-character step along the face oval; frame-to-frame noise-statistic instability in video.

---

## Repository Layout

| Path | Description |
|---|---|
| `pad-engine/` | Packaged library (`pyproject.toml`), 15 deterministic channels, `PadEngine`, `DeepfakeSuzgeci`, `CalibrationProfile`, `HybridPipeline`, CLI, hardened FastAPI service, dual-mode browser demo, `Dockerfile`, benchmark/calibration tools, and `pytest` suite. |
| `pad_mini_katkisi/` | Standalone CFA/sensor provenance module compatible with the `pad_mini` PreControl contract (kept intact with 7 unit tests). |
| `.github/workflows/ci.yml` | Automated `ruff`, `pytest`, CLI, and FastAPI smoke checks on Linux and Windows. |

---

## Quickstart

```bash
cd pad-engine
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[all]"
```

### CLI
```bash
pad-engine kanallar
pad-engine deepfake suspect.jpg --profil profiles/thresholds.synthetic.default.json --pano report.png --json out.json
pad-engine analiz photo.jpg --json pad_out.json --html pad_report.html
pad-engine tam suspect.jpg --paralel --html unified_report.html --json full.json
pad-engine tara ./samples --mod tam --paralel 4 --jsonl report.jsonl --csv summary.csv
pad-engine sunucu --demo    # API + web demo: http://127.0.0.1:8010/demo/
```
Automation exit codes: `KABUL → 0`, `INSAN_INCELEMESI → 2`, `RED → 3`.

### Real-Dataset Calibration & Benchmarking
```bash
# Supports FaceForensics++, Celeb-DF, GenImage, CASIA-FASD, CSV manifests, or real/fake folders
pad-calibrate-deepfake --set /path/to/FaceForensicsPP --format faceforensics --mod tumu --cikti-profil thresholds.real.json
pad-evaluate-deepfake --set /path/to/FaceForensicsPP --format faceforensics --profil thresholds.real.json --cikti report_real

# Synthetic quick check (explicitly tagged as synthetic in reports)
python -m tools.make_deepfake_dataset --adet 32 --cikti data/eval_deepfake
pad-evaluate-deepfake --set data/eval_deepfake --veri-kaynagi sentetik --cikti data/rapor_deepfake
```

### Docker
```bash
cd pad-engine
docker build -t pad-engine:1.3.0 .
docker run --rm -p 8010:8010 pad-engine:1.3.0
# Web demo: http://127.0.0.1:8010/demo/
```

### Optional Hybrid Verifier Interface
Keep the core 100% model-free while plugging in an optional external verifier only for escalated (`INSAN_INCELEMESI`) cases:

```python
from pad import DeepfakeSuzgeci, EscalationPolicy, HybridPipeline, VerifierResult

class CustomVerifier:
    name = "external-verifier"
    def verify(self, ctx, report):
        return VerifierResult(
            verifier_name=self.name,
            verdict="SUPHELI",
            score=0.62,
            confidence=0.80,
            evidence=["External review completed"],
        )

pipeline = HybridPipeline(
    core=DeepfakeSuzgeci(profil="pad-engine/profiles/thresholds.synthetic.default.json"),
    verifier=CustomVerifier(),
    policy=EscalationPolicy(),  # default: triggers only on INSAN_INCELEMESI
)
```

---

## Version History

| Version | Branch / Tag | Summary |
|---|---|---|
| `0.3.0` | `orijinal-v0.3` / `v0.3-orijinal` | Untouched memorial snapshot (original engine + clean baseline correction). |
| `1.0.0` | `v1` / `v1.0.0` | `pyproject.toml` packaging, removed `sys.path.insert`, `pytest` suite, GitHub Actions CI. |
| `1.1.0` | `v1` / `v1.1.0` | Real-dataset benchmark adapter (`FaceForensics++`, `Celeb-DF`, `GenImage`, `CASIA-FASD`, CSV), versioned `thresholds.json` profiles, confidence distributions. |
| `1.2.0` | `v1` / `v1.2.0` | Hardened REST API (size/MIME/magic-byte validation, configurable CORS, guaranteed temp cleanup), dual-mode demo with server heatmap overlay, `Dockerfile`. |
| `1.3.0` | `v1` / `v1.3.0` | Bilingual TR/EN documentation, `CHANGELOG.md`, and optional `ExternalVerifier` / `HybridPipeline` contract. |
| `1.4.0` | `v1` / `v1.4.0` | Single-pass `UnifiedAnalyzer` (`tam`, 15 unique channels), bit-identical parallel execution, thread-safe face tracking + SHA-256 provenance, offline interactive HTML forensic report (`--html`), batch directory scanner (`tara`), non-blocking FastAPI concurrency with isolated heatmaps, and 3-mode web demo. |

---

## Honest Scope & Limitations

- **Synthetic ≠ field accuracy:** The bundled default profile (`thresholds.synthetic.default.json`) and historical sample reports are derived from synthetic data. Real-world accuracy must be measured after calibrating on authorized real datasets.
- **No hidden ML in the core:** Zero CNN/ViT/SVM/learned fusion dependencies exist in `pad`.
- **Non-discriminative cues are excluded:** Features found not to separate real from fake are excluded from scoring, and missing CFA traces are never treated as evidence on their own.
- Not a standalone security control — deploy alongside trusted capture, injection defenses, and identity verification.
