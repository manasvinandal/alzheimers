# Kaggle API Setup Instructions

## Step 1: Get Your Kaggle API Key

1. Go to [https://www.kaggle.com/account](https://www.kaggle.com/account)
2. Scroll down to the "API" section
3. Click "Create New API Token"
4. This will download a file called `kaggle.json`

## Step 2: Set Up the API Key

1. Create the kaggle directory:
   ```bash
   mkdir -p ~/.kaggle
   ```

2. Move the downloaded `kaggle.json` file to the kaggle directory:
   ```bash
   mv ~/Downloads/kaggle.json ~/.kaggle/
   ```

3. Set the correct permissions:
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

## Step 3: Verify Setup

Run this command to verify the setup:
```bash
kaggle datasets list
```

If successful, you should see a list of datasets.

## Alternative: Environment Variables

If you prefer not to use the file method, you can set environment variables:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

## Troubleshooting

- Make sure the `kaggle.json` file is in the correct location: `~/.kaggle/kaggle.json`
- Ensure the file has the correct permissions (600)
- Check that your Kaggle account is verified
- Make sure you have accepted the terms of service for the datasets you want to download
