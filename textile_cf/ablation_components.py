"""Minimal condition patches over the preserved original training implementation."""
from __future__ import annotations
import ast
import hashlib
from pathlib import Path
import types
import torch
from torch import nn
from torchvision import models


class SegNetRGBAction(nn.Module):
    """VGG16-depth SegNet, pool-index unpooling, random initialization, RGB action heads.

    Encoder depths 2/2/3/3/3 and widths 64/128/256/512/512. Decoder has 13
    convolutions and returns matching channel widths for each saved pooling index.
    Only the final pixel classifier is replaced with the same three RGB heads.
    """
    def __init__(self, in_channels=3, base=64, head_softmax=True):
        super().__init__()
        assert base == 64
        self.head_softmax = head_softmax
        widths=[64,128,256,512,512]
        depths=[2,2,3,3,3]
        self.encoders=nn.ModuleList()
        incoming=in_channels
        for width,depth in zip(widths,depths):
            self.encoders.append(self.block([incoming]+[width]*depth))
            incoming=width
        self.decoders=nn.ModuleList([
            self.block([512,512,512,512]),
            self.block([512,512,512,256]),
            self.block([256,256,256,128]),
            self.block([128,128,64]),
            self.block([64,64,64]),
        ])
        self.pool=nn.MaxPool2d(2,2,return_indices=True)
        self.unpool=nn.MaxUnpool2d(2,2)
        self.head_r=nn.Conv2d(64,3,1)
        self.head_g=nn.Conv2d(64,3,1)
        self.head_b=nn.Conv2d(64,3,1)

    @staticmethod
    def block(widths):
        layers=[]
        for incoming,outgoing in zip(widths,widths[1:]):
            layers.extend([nn.Conv2d(incoming,outgoing,3,padding=1,bias=False),
                           nn.BatchNorm2d(outgoing),nn.ReLU(inplace=True)])
        return nn.Sequential(*layers)

    def forward(self,x):
        indices=[];sizes=[]
        for encoder in self.encoders:
            x=encoder(x)
            sizes.append(x.size())
            x,ind=self.pool(x)
            indices.append(ind)
        for decoder,ind,size in zip(self.decoders,reversed(indices),reversed(sizes)):
            x=self.unpool(x,ind,output_size=size)
            x=decoder(x)
        result=tuple(head(x) for head in [self.head_r,self.head_g,self.head_b])
        return tuple(y.softmax(1) for y in result) if self.head_softmax else result


class Classifier(nn.Module):
    def __init__(self,name,num_classes=11,use_imagenet=False):
        super().__init__()
        assert not use_imagenet
        self.name=name
        self.backbone=getattr(models,name)(weights=None)
        if name=='resnet50':
            self.backbone.fc=nn.Linear(self.backbone.fc.in_features,num_classes)
        elif name=='convnext_tiny':
            self.backbone.classifier[2]=nn.Linear(self.backbone.classifier[2].in_features,num_classes)
        elif name=='efficientnet_v2_s':
            self.backbone.classifier[1]=nn.Linear(self.backbone.classifier[1].in_features,num_classes)
        else:
            raise ValueError(name)

    def forward(self,x):
        return self.backbone(x)


def checkpoint_state(checkpoint):
    state=next((checkpoint[k] for k in ['model','model_state_dict','state_dict'] if k in checkpoint),None)
    if state is None:
        raise ValueError('Classifier state missing')
    return {k.removeprefix('module.').removeprefix('backbone.'):v for k,v in state.items()}


def load_classifier(model,path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    state=checkpoint_state(checkpoint)
    base=model.module if isinstance(model,nn.DataParallel) else model
    base.backbone.load_state_dict(state,strict=True)
    actual=base.backbone.state_dict()
    assert all(torch.equal(v.detach().cpu(),state[k]) for k,v in actual.items())
    assert len(checkpoint['class_names'])==11
    base.eval().requires_grad_(False)
    return dict(strict_state_match=True,state_tensors=len(actual),epoch=checkpoint.get('epoch'),
                class_names=checkpoint['class_names'])


def build_module(source_path,classifier_name,condition):
    """No __main__ execution; patch exactly two loss coefficients and one A1 controller.

    Original action mapping, gradient path, optimizer, batch sizes, validation,
    early stopping and checkpoint selection remain the original source functions.
    """
    source=Path(source_path).read_text(encoding='utf-8-sig')
    tree=ast.parse(source)
    coefficient_sites=[];epsilon_sites=[];architecture_sites=[]
    for definition in tree.body:
        if not isinstance(definition,ast.FunctionDef):
            continue
        if definition.name in ['train_one_epoch','run_test_once']:
            hits=0
            for node in ast.walk(definition):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='denom' for t in node.targets):
                    assert isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Add)
                    product=node.value.right
                    assert isinstance(product,ast.BinOp) and isinstance(product.op,ast.Mult)
                    assert isinstance(product.left,ast.Constant) and product.left.value==10.0
                    product.left=ast.Constant(float(condition['mse_lambda']))
                    coefficient_sites.append(dict(function=definition.name,line=node.lineno))
                    hits+=1
            assert hits==1
        if definition.name=='run_for_target_class':
            for node in ast.walk(definition):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='epsilon_train' for t in node.targets):
                    if isinstance(node.value,ast.Constant) and node.value.value==0.2:
                        epsilon_sites.append(node.lineno)
                        if not condition['stochastic']:
                            node.value=ast.Constant(0.0)
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='UNetRGBAction':
                    architecture_sites.append(node.lineno)
                    if condition['generator']=='segnet':
                        node.func=ast.Name(id='SegNetRGBAction',ctx=ast.Load())
    assert len(coefficient_sites)==2 and len(epsilon_sites)==1 and len(architecture_sites)==1
    tree=ast.fix_missing_locations(tree)
    derived_hash=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
    module=types.ModuleType('preserved_ablation_training')
    module.__file__=str(source_path)
    module.__dict__['__name__']='preserved_ablation_training'
    exec(compile(tree,str(source_path),'exec'),module.__dict__)
    module.SegNetRGBAction=SegNetRGBAction
    module.CNN=lambda num_classes=11,use_imagenet=False:Classifier(classifier_name,num_classes,use_imagenet)
    module.load_resnet50_checkpoint_into_cnn=load_classifier
    audit=dict(coefficient_sites=coefficient_sites,epsilon_controller_site=epsilon_sites,
        generator_constructor_site=architecture_sites,derived_ast_sha256=derived_hash,
        condition=condition,original_action_function_unchanged=True,
        original_unet_unchanged=True,original_optimizer_and_early_stopping_unchanged=True)
    return module,audit
