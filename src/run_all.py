"""Run the whole pipeline in order:  python src/run_all.py"""
import time
import features, eda, regression, unsupervised, classification, softmax_gd, train_final

STEPS = [("1. Features", features), ("2. EDA", eda), ("3. Regression", regression),
         ("4. PCA + K-means", unsupervised), ("5. Classification", classification),
         ("6. Softmax from scratch", softmax_gd), ("7. Final models", train_final)]

if __name__ == "__main__":
    for name, mod in STEPS:
        t = time.time()
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        mod.main()
        print(f"-- done in {time.time() - t:.1f}s")
