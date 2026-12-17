import numpy as np,torch
full,single,y,first=torch.load('../O2_ContextRival_1217/diag.pt',weights_only=True)['test']
shuffle=torch.load('shuffle_test.pt',weights_only=True)
np.savez('private.npz',full=full.mean(0),single=single.mean(0),y=y,first=first,seed42=full[2],shuffle=shuffle)
