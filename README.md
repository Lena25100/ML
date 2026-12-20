data = pd.read_csv('data.csv')
labels = pd.read_csv('labels.csv')

print("data shape:", data.shape)
print("labels shape:", labels.shape)
print("\ndata columns:",
data.columns.tolist())
print("\nlabels columns:",
labels.columns.tolist())
print("\ndata head:")
display(data.head())
print("\nlabels head:")
display(labels.head())
print("\ndata info:")
data.info()
print("\nlabels info:")
labels.info()
