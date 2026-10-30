import numpy as np
import torch
from accuracy import accuracy

def calculate_loss(outputs, targets, criteria, args, performance_tracker):
    

    criteria_names = [args.criteria] if type(args.criteria) is str else args.criteria

    for c, (criterion, criterion_name) in enumerate(zip(criteria, criteria_names)):

        # default procedure
        if not hasattr(args, 'criteria_args'):
            weight = 1 / len(criteria)
            select_outputs = outputs
            select_targets = targets

        # if loss configuration is specified
        else:

            C = args.criteria_args

            # get weight
            if 'weights' in args.criteria_args:
                weight = C['weights'][c]
            else:
                weight = 1/len(criteria)

            # select outputs from specified layer
            select_outputs = outputs[C['layers'][c]] if 'layers' in C else outputs

        # if multiple views, ensure this dimension is not entangled with sample/image dimension
        if args.num_views > 1 and len(select_outputs.shape) == 2:
            select_outputs = torch.unflatten(select_outputs, 0,
                                             sizes=(select_outputs.shape[0] // args.num_views, args.num_views))

        # select outputs from specified views
        if hasattr(args, 'criteria_args') and 'views' in C:
            select_outputs = select_outputs[:, C['views'][c]].squeeze()

        # calculate SimCLRLoss
        if 'SimCLR' in criterion_name:
            # self-supervised without targets, supervised with targets
            select_targets = None if criterion_name == 'SimCLRLoss' else targets  # self-sup, no targets

        # calculate all other loss functions

        # standard output, feedforward models or single cycle of recurrent model
        elif len(select_outputs.shape) == 2:
            select_targets = targets
        # for supervised recurrent models, ensure cycle and batch dims are combined
        elif len(select_outputs.shape) == 3:
            select_outputs = select_outputs.reshape(-1, select_outputs.shape[-1])
            select_targets = torch.stack([targets] * select_outputs.shape[1]) \
                .transpose(0, 1).flatten()

        # loss
        if c == 0:
            loss = criterion(select_outputs, select_targets) * weight
        else:
            loss += criterion(select_outputs, select_targets) * weight

        # performance tracker
        loss_value = loss.clone().detach().cpu().numpy()
        performance_tracker[args.criterion].update(loss_value)
        if criterion_name == 'CrossEntropyLoss':
            acc1, acc5 = [x.detach().cpu().item() for x in
                          accuracy(select_outputs, select_targets, (1, 5))]
            performance_tracker['acc1'].update(acc1)
            performance_tracker['acc5'].update(acc5)

    return loss
