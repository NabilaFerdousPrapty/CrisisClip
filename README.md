# 🛰️ CrisisCLIP-X: Explainable Multimodal Disaster AI

CrisisCLIP-X is a Streamlit app that analyzes a disaster-related social media post (image + text). It filters out uninformative posts, identifies the humanitarian category, estimates damage severity and shows which image regions and words drove each prediction.

## Pipeline

```
Image + Text
     │
     ▼
Stage 1: Informativeness ──► Not informative ──► Stop (can be overridden)
     │ Informative
     ▼
Stage 2: Humanitarian category
     │
     ▼
Stage 3: Damage severity
```

| Stage | Classes | Model on top of CLIP |
|---|---|---|
| Informativeness | Informative, Not Informative | LoRA (r=8) + MLP head |
| Humanitarian category | Infrastructure and Utility Damage; Other Relevant Information; Not Humanitarian; Rescue, Volunteering, or Donation Effort; Affected Individuals | LoRA (r=128) + gated fusion |
| Damage severity | Severe, Mild, None | LoRA (r=32) + symmetric fusion |

All stages use `openai/clip-vit-base-patch32`. The work uses the CrisisMMD and MEDIC datasets.

## Explainability

- **Grad-CAM style heatmap:** image regions that influenced the predicted class.
- **Word sensitivity chart:** gradient magnitude for each word.
- **Token attribution plot:** signed Gradient × Input values across embedding dimensions. It resembles a SHAP beeswarm but is not SHAP.
- **Word occlusion:** words whose removal lowers the predicted class score.
- **Cross-model comparison:** cosine similarity of word importance between stages.

## Project structure

```
.
├── app.py             # Streamlit interface and pipeline
├── models.py          # Model architectures and checkpoint loading
├── xai.py             # Grad-CAM and token attribution
├── style.py           # Theme, colors and HTML components
├── requirements.txt   # Python dependencies
├── runtime.txt        # Python version
└── checkpoints/       # Optional local copies of the weights
    ├── best_informativeness_lora.pth
    ├── best_humanitarian_enhanced_lora.pth
    └── best_damage_model.pth
```

## Installation

```bash
git clone <your-repository-url>
cd <your-repository-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Main dependencies: `streamlit`, `torch`, `transformers`, `peft`, `huggingface-hub`, `pillow`, `numpy`, `matplotlib`.

## Model checkpoints

Weights are downloaded from the Hugging Face repository [`nabila-prapty/disaster-classification-models`](https://huggingface.co/nabila-prapty/disaster-classification-models):

```
checkpoints/best_informativeness_lora.pth
checkpoints/best_humanitarian_enhanced_lora.pth
checkpoints/best_damage_model.pth
```

By default the app uses local files if present and otherwise downloads them. You can change the source, repository and revision in the sidebar.

For private repositories or higher rate limits, set `HF_TOKEN` as an environment variable or in Streamlit Secrets:

```toml
HF_TOKEN = "your_token_here"
```

Never commit your token to GitHub.

## Usage

1. Upload a JPG or PNG image.
2. Enter the post text.
3. Click **Generate Disaster Intelligence Report**.

Example text: *"Streets flooded near downtown, several homes damaged."*

Sidebar options let you run all stages regardless of the informativeness result, or turn off explanations.

## Deployment (Streamlit Community Cloud)

1. Push the project to GitHub.
2. Create a new app and select `app.py` as the entry point.
3. Add `HF_TOKEN` under Secrets if needed.

Models are loaded one at a time and released to limit memory use, so each run takes longer.

## Troubleshooting

| Problem | Solution |
|---|---|
| `Can't load the model for 'openai/clip-vit-base-patch32'` | `models.py` loads safetensors weights from `revision="refs/pr/15"`. Check that this is in place and that Hugging Face is reachable. |
| Images show as broken boxes | `app.py` embeds images as base64. Make sure you're running the latest version. |
| App crashes while loading models | It may be out of memory. Check the app logs and turn off explanations. |

## Limitations

- English-style text only is cleaned properly; non-Latin characters are removed.
- CLIP reads at most 77 tokens, so long posts are cut off.
- Explanations are approximations and do not prove why a model made a decision.
- This is a research demo. Do not use it as the only basis for emergency decisions.

## Author

Nabila Ferdous Prapty, B.Sc. in Electrical and Computer Engineering, RUET, Bangladesh
