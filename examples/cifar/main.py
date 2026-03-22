from __future__ import print_function
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms, models

# Add project root to Python path to allow importing 'schedulefree'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from schedulefree.adamw_schedulefree_variants import AdamWScheduleFreeVariants


def build_cifar_resnet(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(num_classes=num_classes)
    # Adapt for CIFAR resolution: 32x32
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def train(args, model, device, train_loader, optimizer, epoch, writer):
    model.train()
    optimizer.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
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
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset), accuracy))

    writer.add_scalar('Loss/test', test_loss, epoch)
    writer.add_scalar('Accuracy/test', accuracy, epoch)
    return test_loss, accuracy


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
    # Workaround for VS Code passing internal content ref args
    sys.argv = [arg for arg in sys.argv if not arg.startswith('http://_vscodecontentref_')]
    parser = argparse.ArgumentParser(description='CIFAR-10/100 (Schedule-Free Variants)')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'],
                        help='dataset to use')
    parser.add_argument('--batch-size', type=int, default=128, metavar='N',
                        help='input batch size for training (default: 128)')
    parser.add_argument('--test-batch-size', type=int, default=256, metavar='N',
                        help='input batch size for testing (default: 256)')
    parser.add_argument('--epochs', type=int, default=200, metavar='N',
                        help='number of epochs to train (default: 200)')
    parser.add_argument('--lr', type=float, default=0.0025, metavar='LR',
                        help='learning rate (default: 0.0025)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='weight decay value (default: 1e-4)')
    parser.add_argument('--ema-gamma', type=float, default=0.99,
                        help='ema gamma for ema_z (default: 0.99)')
    parser.add_argument('--weight-lr-power', type=float, default=2.0,
                        help='weight lr power for x averaging (default: 2.0)')
    parser.add_argument('--warmup-steps', type=int, default=0,
                        help='warmup steps (default: 0)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=50, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    parser.add_argument('--decay_on', type=str, default='y', choices=['y', 'x', 'z', 'ema_z'],
                        help='Where to apply weight decay')
    parser.add_argument('--log_dir', type=str, default='cifar_logs',
                        help='Directory for TensorBoard logs and results')
    parser.add_argument('--data-dir', type=str, default=os.path.join('..', 'data'),
                        help='dataset directory (default: ../data)')
    args = parser.parse_args()

    use_cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if use_cuda else "cpu")

    # CIFAR data augmentation per paper-style setup
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if args.dataset == 'cifar10':
        train_set = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_transform)
        test_set = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=test_transform)
        num_classes = 10
    else:
        train_set = datasets.CIFAR100(args.data_dir, train=True, download=True, transform=train_transform)
        test_set = datasets.CIFAR100(args.data_dir, train=False, download=True, transform=test_transform)
        num_classes = 100

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False, num_workers=2)

    model = build_cifar_resnet(num_classes=num_classes).to(device)

    optimizer = AdamWScheduleFreeVariants(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        ema_gamma=args.ema_gamma,
        weight_lr_power=args.weight_lr_power,
        decay_on=args.decay_on,
    )

    log_path = os.path.join(args.log_dir, f'{args.dataset}_decay_{args.decay_on}_seed_{args.seed}')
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
            f.write('dataset,decay_on,seed,final_accuracy\n')
        f.write(f'{args.dataset},{args.decay_on},{args.seed},{final_accuracy}\n')

    writer.close()


if __name__ == '__main__':
    main()
