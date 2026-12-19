"""
Setup script for Alzheimer's Disease Classification using ANFIS
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing packages: {e}")
        return False

def check_kaggle_setup():
    """Check if Kaggle API is set up"""
    kaggle_dir = os.path.expanduser("~/.kaggle")
    kaggle_file = os.path.join(kaggle_dir, "kaggle.json")
    
    if os.path.exists(kaggle_file):
        print("✓ Kaggle API key found!")
        return True
    else:
        print("✗ Kaggle API key not found!")
        print("Please follow these steps to set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click 'Create New API Token'")
        print("3. Download the kaggle.json file")
        print("4. Place it in ~/.kaggle/ directory")
        print("5. Set permissions: chmod 600 ~/.kaggle/kaggle.json")
        return False

def create_directories():
    """Create necessary directories"""
    directories = ['data', 'results']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def run_demo():
    """Run the demo script"""
    print("\nRunning demo with sample data...")
    try:
        subprocess.check_call([sys.executable, "demo.py"])
        print("✓ Demo completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running demo: {e}")
        return False

def main():
    """Main setup function"""
    print("="*60)
    print("ALZHEIMER'S DISEASE CLASSIFICATION SETUP")
    print("="*60)
    
    # Step 1: Install requirements
    if not install_requirements():
        print("Setup failed at package installation!")
        return False
    
    # Step 2: Create directories
    create_directories()
    
    # Step 3: Check Kaggle setup
    kaggle_ready = check_kaggle_setup()
    
    # Step 4: Run demo
    print("\n" + "="*40)
    print("RUNNING DEMO")
    print("="*40)
    
    if run_demo():
        print("\n" + "="*60)
        print("SETUP COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\nNext steps:")
        print("1. If you want to use real Kaggle data:")
        print("   - Set up your Kaggle API key (see instructions above)")
        print("   - Run: python main_pipeline.py")
        print("\n2. To run the demo again:")
        print("   - Run: python demo.py")
        print("\n3. To explore the code:")
        print("   - Check the individual modules in the project")
        print("   - Read the README.md for detailed documentation")
        
        return True
    else:
        print("Setup completed with warnings. Check the output above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
