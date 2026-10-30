from torch import nn

def get_criteria(criteria_names):

    criteria, metrics = [], []

    if type(criteria_names) == str:
        criteria_names = [criteria_names]

    for c in criteria_names:

        # loss function
        if hasattr(nn, c):
            criteria.append(getattr(nn, c)())
        elif c == 'SimCLRLoss':
            from utils.SimCLRLoss import SimCLRLoss
            criteria.append(SimCLRLoss())
        else:
            Exception(f'loss function {c} not recognized')

        # non-loss metrics
        metrics.append(c)
        if 'CrossEntropyLoss' in criteria_names:
            metrics.extend(['acc1', 'acc5'])
    
    return criteria, metrics





