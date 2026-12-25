# Running RL Training on Kaggle

This guide explains how to train the RL agent for the SmarTraid scanner on Kaggle.

## Prerequisites

1. **Kaggle Account**: Create one at [kaggle.com](https://kaggle.com)
2. **API Token**: Download from Kaggle settings → API → "Create New API Token"
3. **Project Dataset**: Upload this project to Kaggle Datasets or use Git

## Setup Steps

### Option A: Upload Project as Dataset (Recommended)

1. Go to [kaggle.com/datasets/create](https://kaggle.com/datasets/create)
2. Upload the SP500_scanner project folder
3. Name it something like `sp500-scanner`
4. Make it private and create

### Option B: Clone from GitHub in Notebook

The notebook includes a fallback to clone from GitHub if the dataset is not available.

## Running the Notebook

1. **Create a Kaggle Notebook**:
   - Go to [kaggle.com/code](https://kaggle.com/code)
   - New notebook → Python
   - Add the input dataset (Option A) or leave blank for GitHub clone

2. **Copy the notebook code**:
   - Open `kaggle_rl_training.ipynb` from this repo
   - Copy cells into your Kaggle notebook

3. **Enable GPU**:
   - Click "Notebook settings" (⚙️)
   - Accelerator: GPU

4. **Run the notebook**:
   - Start from the top and run each cell
   - Monitor the training progress in cell #9

## Configuration

The notebook trains on 5 symbols by default (AAPL, MSFT, NVDA, GOOGL, AMZN) with 40 updates for quick training.

To adjust:

```python
TRAINING_CONFIG = {
    'symbols': ['AAPL', 'MSFT', ...],  # Add/remove symbols
    'updates': 40,                      # Total updates (increase for better results)
    'rollout_steps': 256,              # Steps per rollout
    'period': '5y',                    # Historical period
}
```

### Recommended Settings by Training Time:

| Time  | Updates | Symbols | Notes |
|-------|---------|---------|-------|
| 5 min | 10-20   | 3-5     | Quick test |
| 20 min| 40-50   | 5-10    | Good baseline |
| 1 hour| 100+    | 15-20   | Best results |

## Output Files

After training, download these from `/kaggle/working/`:

- **`rl_checkpoints/best.pt`** — Best model checkpoint (copy to `server/rl/checkpoints/best.pt`)
- **`rl_runs/<run_name>/best.pt`** — Run-specific checkpoint
- **`rl_runs/<run_name>/history.json`** — Training metrics over time
- **`rl_runs/<run_name>/manifest.json`** — Configuration snapshot

## Integrating Results

1. Download `rl_checkpoints/best.pt` from Kaggle
2. Copy to `server/rl/checkpoints/best.pt` in your local project
3. The scanner will automatically use it:
   ```bash
   python server/run.py     # Web dashboard uses best.pt
   python server/main.py    # CLI scanner uses best.pt
   ```

## Memory & Speed Tips

- **Reduce memory use**: Lower `cfg.ppo.batch_size` in cell #5
- **Faster training**: Fewer symbols or shorter period (e.g., '2y')
- **Better results**: More updates and symbols (takes longer)
- **GPU not available?**: Set `device='cpu'` in cell #3 (slower)

## Troubleshooting

### "Project not found"
- Ensure the dataset is uploaded to Kaggle with correct name
- Or GitHub clone will run automatically

### Out of memory
- Reduce `rollout_steps` to 128 in TRAINING_CONFIG
- Use fewer symbols
- Switch to CPU (slower but works)

### Download timeout
- Data downloads might timeout on slow connections
- Run multiple times; yfinance retries help

### Training is slow
- Check "GPU/CPU" indicator in notebook settings
- GPU makes training ~3-5x faster
- Consider fewer symbols or updates for testing

## Next Steps

After training completes:

1. **Review results** in the history.json chart
2. **Download checkpoints** to your local machine
3. **Test with scanner**:
   ```bash
   python server/main.py --symbols AAPL,MSFT --once
   ```
4. **Run full scanner** to validate on live signals

## Sharing Results

The notebook saves a `manifest.json` with full config. Share this with:
- Configuration details (symbols, period, feature list)
- Validation performance (ROI, Sharpe, win rate)
- Reproducibility info

## Limits & Costs

- **Free Kaggle**: 20 hours GPU/week, 30h CPU/week
- **Notebook kernels**: Max 20 hours per run
- **Data quota**: 100 GB input/20 GB output per week
- This training fits comfortably in free tier

---

**Questions?** Check the notebook comments or README.md for more details on the project structure.
