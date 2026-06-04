from datasets import load_dataset
ds = load_dataset("glue", "mrpc")
for i in range(5):
    print(ds["train"][i])
