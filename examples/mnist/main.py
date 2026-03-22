from __future__ import print_function
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

# Add project root to Python path to allow importing 'schedulefree'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from schedulefree.adamw_schedulefree_variants import AdamWScheduleFreeVariants


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


def train(args, model, device, train_loader, optimizer, epoch, writer):
    model.train()
    optimizer.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * data.size(0)
        if batch_idx % args.log_interval == 0:
            step = (epoch - 1) * len(train_loader) + batch_idx
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            writer.add_scalar('Loss/train', loss.item(), step)

            # Log sequence norms for volatility analysis
            with torch.no_grad():
                y_norm, z_norm = 0.0, 0.0
                for group in optimizer.param_groups:
                    for p in group['params']:
                        state = optimizer.state[p]
                        if 'y' in state and 'z' in state:
                            y_norm += state['y'].norm().item() ** 2
                            z_norm += state['z'].norm().item() ** 2
                writer.add_scalar('SequenceNorm/y_norm', np.sqrt(y_norm), step)
                writer.add_scalar('SequenceNorm/z_norm', np.sqrt(z_norm), step)
            if args.dry_run:
                break
    avg_loss = running_loss / len(train_loader.dataset)
    return avg_loss


def test(model, optimizer, device, test_loader, epoch, writer):
    model.eval()
    optimizer.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    writer.add_scalar('Loss/test', test_loss, epoch)
    writer.add_scalar('Accuracy/test', 100. * correct / len(test_loader.dataset), epoch)
    return test_loss, 100. * correct / len(test_loader.dataset)


def compute_sequence_norms(optimizer):
    x_norm, y_norm, z_norm = 0.0, 0.0, 0.0
    with torch.no_grad():
        for group in optimizer.param_groups:
            for p in group['params']:
                state = optimizer.state[p]
                if 'x' in state and 'y' in state and 'z' in state:
                    x_norm += state['x'].norm().item() ** 2
                    y_norm += state['y'].norm().item() ** 2
                    z_norm += state['z'].norm().item() ** 2
    return np.sqrt(x_norm), np.sqrt(y_norm), np.sqrt(z_norm)


def compute_layer_stats(model, optimizer):
    rows = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            state = optimizer.state.get(p, {})
            if 'x' in state and 'y' in state and 'z' in state:
                x = state['x']
                y = state['y']
                z = state['z']
                rows.append({
                    'param': name,
                    'x_norm': float(x.norm().item()),
                    'y_norm': float(y.norm().item()),
                    'z_norm': float(z.norm().item()),
                    'x_mean': float(x.mean().item()),
                    'x_std': float(x.std().item()),
                    'y_mean': float(y.mean().item()),
                    'y_std': float(y.std().item()),
                    'z_mean': float(z.mean().item()),
                    'z_std': float(z.std().item()),
                })
    return rows


def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example (Schedule-Free Variants)')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=14, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=0.0025, metavar='LR',
                        help='learning rate (default: 0.0025)')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='weight decay value (default: 0.01)')
    parser.add_argument('--ema-gamma', type=float, default=0.99,
                        help='ema gamma for ema_z (default: 0.99)')
    parser.add_argument('--weight-lr-power', type=float, default=2.0,
                        help='weight lr power for x averaging (default: 2.0)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--no-mps', action='store_true', default=False,
                        help='disables macOS GPU training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    parser.add_argument('--decay_on', type=str, default='y', choices=['y', 'x', 'z', 'ema_z'],
                        help='Where to apply weight decay')
    parser.add_argument('--log_dir', type=str, default='mnist_logs',
                        help='Directory for TensorBoard logs and results')
    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    use_mps = not args.no_mps and torch.backends.mps.is_available()

    torch.manual_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data')
    dataset1 = datasets.MNIST(data_path, train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST(data_path, train=False,
                       transform=transform)
    train_loader = torch.utils.data.DataLoader(dataset1,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2, **test_kwargs)

    model = Net().to(device)
    optimizer = AdamWScheduleFreeVariants(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_gamma=args.ema_gamma,
        weight_lr_power=args.weight_lr_power,
        decay_on=args.decay_on,
    )

    log_path = os.path.join(args.log_dir, f'decay_{args.decay_on}_seed_{args.seed}')
    os.makedirs(log_path, exist_ok=True)
    writer = SummaryWriter(log_path)

    best_accuracy = 0.0
    final_accuracy = 0.0
    epoch_results_file = os.path.join(log_path, 'epoch_results.csv')
    if not os.path.exists(epoch_results_file):
        with open(epoch_results_file, 'w') as f:
            f.write('epoch,train_loss,test_loss,accuracy,x_norm,y_norm,z_norm\n')
    layer_stats_file = os.path.join(log_path, 'layer_stats.csv')
    if not os.path.exists(layer_stats_file):
        with open(layer_stats_file, 'w') as f:
            f.write('epoch,param,x_norm,y_norm,z_norm,x_mean,x_std,y_mean,y_std,z_mean,z_std\n')

    for epoch in range(1, args.epochs + 1):
        train_loss = train(args, model, device, train_loader, optimizer, epoch, writer)
        test_loss, accuracy = test(model, optimizer, device, test_loader, epoch, writer)
        final_accuracy = accuracy

        x_norm, y_norm, z_norm = compute_sequence_norms(optimizer)
        writer.add_scalar('SequenceNorm/x_norm_epoch', x_norm, epoch)
        writer.add_scalar('SequenceNorm/y_norm_epoch', y_norm, epoch)
        writer.add_scalar('SequenceNorm/z_norm_epoch', z_norm, epoch)

        with open(epoch_results_file, 'a') as f:
            f.write(f'{epoch},{train_loss:.6f},{test_loss:.6f},{accuracy:.4f},{x_norm:.6f},{y_norm:.6f},{z_norm:.6f}\n')

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            if args.save_model:
                optimizer.eval()
                torch.save(model.state_dict(), os.path.join(log_path, 'best_model.pt'))

        layer_rows = compute_layer_stats(model, optimizer)
        if layer_rows:
            with open(layer_stats_file, 'a') as f:
                for row in layer_rows:
                    f.write(
                        f"{epoch},{row['param']},{row['x_norm']:.6f},{row['y_norm']:.6f},{row['z_norm']:.6f},"
                        f"{row['x_mean']:.6f},{row['x_std']:.6f},{row['y_mean']:.6f},{row['y_std']:.6f},"
                        f"{row['z_mean']:.6f},{row['z_std']:.6f}\n"
                    )

    results_file = os.path.join(args.log_dir, 'results.csv')
    is_new_file = not os.path.exists(results_file)
    with open(results_file, 'a') as f:
        if is_new_file:
            f.write('decay_on,seed,final_accuracy\n')
        f.write(f'{args.decay_on},{args.seed},{final_accuracy}\n')

    writer.close()


if __name__ == '__main__':
    main()
