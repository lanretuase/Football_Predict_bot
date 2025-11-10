"""
Script to organize Football Predict Bot files into proper structure
"""
import os
import shutil
from pathlib import Path

# Base directories
source_dir = Path("c:/Users/pc/Documents/FootballPredict_Bot")
target_dir = Path("c:/Users/pc/Documents/FootballPredict_Bot/football_predict")

# File mappings
file_mappings = {
    # BTTS files
    "btts": [
        "btts_ensemble_predictor.py",
        "btts_statistical_model.py",
        "btts_xg_model.py",
        "btts_ml_model.py",
        "btts_feature_engineer.py",
        "btts_performance_tracker.py",
        "btts_main_predictor.py",
        "btts_config.py",
        "btts_bot_main.py",
        "btts_bot_example.py",
        "btts_ml_enhanced.py",
    ],
    # Double Chance files
    "double_chance": [
        "doublechance_analyzer.py",
        "double_chance_predictor.py",
        "doublechance_config.py",
        "doublechance_bot_main.py",
        "doublechance_bot_example.py",
        "doublechance_ml_enhanced.py",
        "doublechance_config_enhanced.py",
    ],
    # Even/Odd files
    "even_odd": [
        "evenodd_feature_engineer.py",
        "evenodd_config.py",
        "evenodd_bot_main.py",
        "evenodd_bot_example.py",
        "evenodd_ml_enhanced.py",
    ],
    # Core files
    "core": [
        "core/data_collector.py",
        "core/ml_models.py",
        "core/odds_scraper.py",
        "core/betting_engine.py",
        "core/feature_engineering.py",
        "core/database.py",
    ],
    # Utils
    "utils": [
        "utils/logger.py",
        "utils/helpers.py",
        "utils/validators.py",
        "utils/fetch_odds.py",
    ],
}

def copy_files():
    """Copy files to new structure"""
    copied = 0
    skipped = 0
    
    for folder, files in file_mappings.items():
        target_folder = target_dir / folder
        target_folder.mkdir(parents=True, exist_ok=True)
        
        # Create __init__.py
        init_file = target_folder / "__init__.py"
        if not init_file.exists():
            init_file.write_text(f'"""{folder.upper()} Module"""\n')
        
        for file in files:
            source_file = source_dir / file
            if source_file.exists():
                target_file = target_folder / source_file.name
                try:
                    shutil.copy2(source_file, target_file)
                    print(f"[OK] Copied: {file} -> {folder}/")
                    copied += 1
                except Exception as e:
                    print(f"[ERROR] Error copying {file}: {e}")
                    skipped += 1
            else:
                print(f"[SKIP] Not found: {file}")
                skipped += 1
    
    print(f"\n[SUMMARY] {copied} files copied, {skipped} skipped")

if __name__ == "__main__":
    print("Organizing Football Predict Bot files...\n")
    copy_files()
    print("\nOrganization complete!")
