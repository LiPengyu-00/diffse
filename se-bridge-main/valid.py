import os
os.environ["CUDA_VISIBLE_DEVICES"] = '4'
import glob
from argparse import ArgumentParser
import os 
from os.path import join
from torchaudio import load
from soundfile import write,read
from tqdm import tqdm
import numpy as np
from pesq import pesq
import pandas as pd
from pystoi import stoi
from sgmse.util.other import energy_ratios, mean_std
from sgmse.model import Consistency_BB_Model
from sgmse.util.other import ensure_dir, pad_spec

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--test_dir", default="", type=str,  help='Directory containing the test data (must have subdirectory noisy/)')
    parser.add_argument("--enhanced_dir",default="", type=str,  help='Directory containing the enhanced data')
    parser.add_argument("--ckpt", type=str,default="",  help='Path to model checkpoint.')
    parser.add_argument("--N", type=int, default=30, help="Number of reverse steps")
    args = parser.parse_args()

    noisy_dir = join(args.test_dir, 'noisy/')
    clean_dir = join(args.test_dir, "clean/")
    checkpoint_file = args.ckpt
    target_dir = args.enhanced_dir
    ensure_dir(target_dir)

    # Settings
    sr = 16000

    # Load score model 
    model_cls = Consistency_BB_Model
    model = model_cls.load_from_checkpoint(
        args.ckpt, batch_size=1, num_workers=0)
    model.eval()
    model.cuda()
    noisy_files = sorted(glob.glob('{}/*.wav'.format(noisy_dir)))
    total_rtf = 0
    num_files = len(noisy_files)
    for noisy_file in tqdm(noisy_files):
        filename = noisy_file.split('/')[-1]
        # Load wav
        y, sr = load(noisy_file) 
        assert sr == 16000, "Pretrained models worked wth sampling rate of 16000"
        x_hat,rtf = model.enhance(y,steps=1)
        total_rtf += rtf
        # Write enhanced wav file
        write(f'{args.enhanced_dir}/{os.path.basename(noisy_file)}', x_hat, 16000)
    print('rtf:{}'.format(total_rtf / num_files))
    # Get metrics
    data = {"filename": [], "pesq": [], "estoi": [], "si_sdr": [], "si_sir": [],  "si_sar": []}
    for noisy_file in tqdm(noisy_files):
        filename = noisy_file.split('/')[-1]
        x, _ = read(join(clean_dir, filename))
        y, _ = read(noisy_file)
        n = y - x 
        x_method, _ = read(join(target_dir, filename))

        data["filename"].append(filename)
        data["pesq"].append(pesq(sr, x, x_method, 'wb'))
        data["estoi"].append(stoi(x, x_method, sr, extended=True))
        data["si_sdr"].append(energy_ratios(x_method, x, n)[0])
        data["si_sir"].append(energy_ratios(x_method, x, n)[1])
        data["si_sar"].append(energy_ratios(x_method, x, n)[2])

    # Save results as DataFrame    
    df = pd.DataFrame(data)
    print(target_dir)
    print("PESQ: {:.2f} ± {:.2f}".format(*mean_std(df["pesq"].to_numpy())))
    print("ESTOI: {:.2f} ± {:.2f}".format(*mean_std(df["estoi"].to_numpy())))
    print("SI-SDR: {:.1f} ± {:.1f}".format(*mean_std(df["si_sdr"].to_numpy())))
    print("SI-SIR: {:.1f} ± {:.1f}".format(*mean_std(df["si_sir"].to_numpy())))
    print("SI-SAR: {:.1f} ± {:.1f}".format(*mean_std(df["si_sar"].to_numpy())))

    # Save DataFrame as csv file
    df.to_csv(join(target_dir, "_results.csv"), index=False)