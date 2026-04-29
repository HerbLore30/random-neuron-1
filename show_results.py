import json
with open('dataset_test_results.json') as f:
    results = json.load(f)
print("=" * 70)
print("  Dataset        Size    Classes   Test Accuracy       Speed     ")
print("-" * 70)
for r in results:
    acc = r['test_acc']
    print(f"  {r['dataset']:<12}  {r['size']:<5}  {r['n_classes']:>2}         {acc:.4f} ({acc*100:.1f}%)    {r['encode_speed']:.0f} img/s")
print("=" * 70)
print("  Core model: 0%% modified")
