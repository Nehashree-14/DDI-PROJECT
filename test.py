from ogb.linkproppred import LinkPropPredDataset

dataset = LinkPropPredDataset(name="ogbl-ddi")
data = dataset[0]

print("Number of drugs (nodes):", data['num_nodes'])
print("Edge index shape:", data['edge_index'].shape)

split_edge = dataset.get_edge_split()

print("Train edges:", split_edge['train']['edge'].shape[0])
print("Validation edges:", split_edge['valid']['edge'].shape[0])
print("Test edges:", split_edge['test']['edge'].shape[0])