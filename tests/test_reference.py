import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import torch
import comfy.options
comfy.options.enable_args_parsing()

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pyro_mir_reference", ROOT/"__init__.py",
    submodule_search_locations=[str(ROOT)])
pkg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pkg
spec.loader.exec_module(pkg)
from pyro_mir_reference.modules.mythos_identity_recurrence import MythosIdentityRecurrence
from pyro_mir_reference.modules.multi_identity_recurrence import IdentityBankRuntime, apply_identity_banks, validate_exclusive_masks
from pyro_mir_reference.modules.temporal_ownership import mask_to_video_tokens
from pyro_mir_reference.nodes.ltx23_mir import MIR_NOOP_CHECKPOINT

class Model:
    def __init__(self, layers=48):
        self.model=SimpleNamespace(
            model_config=SimpleNamespace(unet_config={"image_model":"ltxav","num_layers":layers}),
            diffusion_model=SimpleNamespace(inner_dim=8,in_channels=3),
            process_latent_in=lambda x:x)
    def clone(self): return Model()
    def add_object_patch(self, key, value): self.adapter=value
    def set_model_patch_replace(self, callback, kind, block, index):
        assert (kind,block,index)==("dit","double_block",35)
        self.callback=callback
    def add_wrapper_with_key(self, kind, key, callback): self.wrapper=callback

class VAE:
    def encode(self, pixels):
        return pixels.permute(0,3,1,2).unsqueeze(2)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x=torch.randn(1,4,8)
        self.mem=torch.randn(1,2,3)
        self.latent=torch.randn(1,3,1,2,2)
        self.refs=torch.rand(2,4,4,3)
        self.a=torch.tensor([[1.,0.],[1.,0.]])
        self.b=1-self.a
    def adapter(self): return MythosIdentityRecurrence(8,3,4)
    def test_exact_eval_noop(self):
        self.assertIs(self.adapter().eval()(self.x,self.mem),self.x)
    def test_initial_training_has_nonzero_gradient(self):
        m=self.adapter().train()
        y=m(self.x,self.mem)
        self.assertTrue(torch.equal(y,self.x))
        y.sum().backward()
        self.assertGreater(float(m.delta_up.grad.abs().sum()),0)
    def test_two_active_banks_affect_only_owned_tokens_at_hook(self):
        m,n=self.adapter().eval(),self.adapter().eval()
        with torch.no_grad():
            m.delta_up.fill_(.1)
            n.delta_up.fill_(.2)
        a=torch.tensor([[[1.],[0.],[0.],[0.]]])
        b=torch.tensor([[[0.],[0.],[0.],[1.]]])
        left,right=IdentityBankRuntime(m,self.mem,a,"A"),IdentityBankRuntime(n,-self.mem,b,"B")
        result=apply_identity_banks(self.x,(left,right))
        self.assertTrue(torch.equal(result[:,1:3],self.x[:,1:3]))
        for i,bank in ((0,left),(3,right)):
            y=bank.module(self.x,bank.memory,bank.mask)
            self.assertTrue(torch.equal(result[:,i],y[:,i]))
            self.assertFalse(torch.equal(y[:,i],self.x[:,i]))
    def test_invalid_ownership(self):
        for bad in (self.a,torch.zeros_like(self.a),self.a*float("nan"),self.a[:1]):
            with self.assertRaises(ValueError): validate_exclusive_masks([self.a,bad])
    def test_temporal_and_writable_mask(self):
        lat=self.latent.repeat(1,1,2,1,1)
        mask=torch.stack([self.a,self.b])
        writable=torch.ones(1,1,2,2,2)
        writable[:,:,1]=0
        result=mask_to_video_tokens(mask,lat,writable)
        self.assertTrue(torch.equal(result[0,:4,0],self.a.flatten()))
        self.assertEqual(result[0,4:].count_nonzero().item(),0)
    def invoke(self, m):
        audio=torch.tensor([5.])
        pair=[self.x,audio]
        opts={}
        def go(*args, **kw):
            return m.callback({"transformer_options":args[5]}, {"original_block":lambda _:{"img":pair}})
        result=m.wrapper(go,self.latent,None,None,None,transformer_options=opts)["img"]
        self.assertIs(result,pair)
        self.assertIs(result[1],audio)
        self.assertEqual(opts,{})
    def test_single_patch(self):
        node=pkg.NODE_CLASS_MAPPINGS["PyroMIRReferenceSingle"]()
        model=Model()
        self.assertIs(node.patch(model,None,None,False)[0],model)
        self.invoke(node.patch(model,VAE(),self.refs,rank=4)[0])
        with self.assertRaises(ValueError): node.patch(Model(47),VAE(),self.refs)
        with self.assertRaises(ValueError): node.patch(model,VAE(),self.refs,mir_checkpoint="private.safetensors")
    def test_dual_patch(self):
        node=pkg.NODE_CLASS_MAPPINGS["PyroMIRReferenceDual"]()
        self.invoke(node.patch(Model(),VAE(),self.refs,self.a,MIR_NOOP_CHECKPOINT,
            self.refs,self.b,MIR_NOOP_CHECKPOINT,rank=4)[0])
    def test_api_helper(self):
        spec=importlib.util.spec_from_file_location("insert_mir",ROOT/"tools/insert_mir.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        src={k:{"inputs":{}} for k in "1234"}
        src["4"]["inputs"]["model"]=["1",1]
        out=module.insert(src,"1","2","3","4")
        self.assertEqual(src["4"]["inputs"]["model"],["1",1])
        self.assertEqual(out["4"]["inputs"]["model"],["5",0])
        self.assertEqual(out["5"]["inputs"]["model"],["1",1])

if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]],verbosity=2)

