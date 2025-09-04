import os

from pytorch_lightning import Trainer

local_env = os.environ.copy()
local_env["PATH"] = "/home/lpy524//ls/envs/sg/bin:" + local_env["PATH"]
os.environ.update(local_env)
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = '6'
import argparse
from argparse import ArgumentParser
import pytorch_lightning as pl
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from backbones.shared import BackboneRegistry
from data_module import SpecsDataModule
from model import Consistency_BB_Model

def get_argparse_groups(parser):
     groups = {}
     for group in parser._action_groups:
          group_dict = { a.dest: getattr(args, a.dest, None) for a in group._group_actions }
          groups[group.title] = argparse.Namespace(**group_dict)
     return groups

if __name__ == '__main__':
     
     base_parser = ArgumentParser(add_help=False)
     parser = ArgumentParser()
     for parser_ in (base_parser, parser):
          parser_.add_argument("--backbone", type=str, choices=BackboneRegistry.get_all_names(), default="ncsnpp")
          parser_.add_argument("--no_wandb",default=True, action='store_true', help="Turn off logging to W&B, using local default logger instead")
          
     temp_args, _ = base_parser.parse_known_args()

     backbone_cls = BackboneRegistry.get_by_name(temp_args.backbone)
     parser = pl.Trainer.add_argparse_args(parser)
     Consistency_BB_Model.add_argparse_args(
          parser.add_argument_group("ScoreModel", description=Consistency_BB_Model.__name__))
     backbone_cls.add_argparse_args(
          parser.add_argument_group("Backbone", description=backbone_cls.__name__))
     # Add data module args
     data_module_cls = SpecsDataModule
     data_module_cls.add_argparse_args(
          parser.add_argument_group("DataModule", description=data_module_cls.__name__))
     # Parse args and separate into groups
     args = parser.parse_args()
     arg_groups = get_argparse_groups(parser)

     model_cls = Consistency_BB_Model 
     
     model = model_cls(
          backbone=args.backbone, data_module_cls=data_module_cls,
          **{
               **vars(arg_groups['Backbone']),
               **vars(arg_groups['DataModule'])
          }
     )
     
     logger = TensorBoardLogger(save_dir="logs", name="tensorboard",default_hp_metric=False)
     callbacks = [ModelCheckpoint(dirpath=f"logs/{logger.version}", save_last=True, filename='{epoch}-last')]
     if args.num_eval_files:
          checkpoint_callback_pesq = ModelCheckpoint(dirpath=f"logs/{logger.version}", 
               save_top_k=2, monitor="pesq", mode="max", filename='{epoch}-{pesq:.2f}')
          checkpoint_callback_si_sdr = ModelCheckpoint(dirpath=f"logs/{logger.version}", 
               save_top_k=2, monitor="si_sdr", mode="max", filename='{epoch}-{si_sdr:.2f}')
          callbacks += [checkpoint_callback_pesq, checkpoint_callback_si_sdr]

     trainer = pl.Trainer.from_argparse_args(
          arg_groups['pl.Trainer'],
          accumulate_grad_batches= 4,
          #precision=16,
          max_epochs=200,
          accelerator='gpu',
          devices=3,
          strategy=DDPStrategy(find_unused_parameters=False),
          logger=logger,
          log_every_n_steps=10,
          num_sanity_val_steps=0,
          callbacks=callbacks,
     )
     trainer.fit(model)
