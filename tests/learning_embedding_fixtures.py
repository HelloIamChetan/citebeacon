"""Transparent synthetic graph/tokenizer generator, test-only onnx dependency."""
import hashlib
import json
from pathlib import Path


def write_json(path,value):
    Path(path).write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')
    return Path(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_profile(folder, *, dimension=3, context=512, mean=False, external=False,
                 segments=True, leading=2, pad=5, output='hidden', extra_input=False,
                 no_specials=False):
    import numpy as np
    import onnx
    from onnx import helper,TensorProto,numpy_helper
    from tokenizers import Tokenizer,models,pre_tokenizers,processors,normalizers,AddedToken
    folder=Path(folder);folder.mkdir()
    words=['[UNK]','room','[CLS]','[SEP]','claim','[PAD]','waiting','maternity',
           'qualification','probe','warmup','limit','days','hospital','policy','expense']
    words[leading],words[2]=words[2],words[leading]
    original_pad=words.index('[PAD]');words[pad],words[original_pad]=words[original_pad],words[pad]
    # Avoid collisions between selected special IDs in fixture callers.
    vocab={word:i for i,word in enumerate(words)}
    tok=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
    tok.normalizer=normalizers.Lowercase();tok.pre_tokenizer=pre_tokenizers.Whitespace()
    lead=vocab['[CLS]'];tail=vocab['[SEP]'];padding=vocab['[PAD]']
    tok.add_special_tokens([AddedToken(w,special=True) for w in ('[CLS]','[SEP]','[PAD]')])
    if not no_specials:
        tok.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',
                                  special_tokens=[('[CLS]',lead),('[SEP]',tail)])
    tok.save(str(folder/'tokenizer.json'))
    inputs=[helper.make_tensor_value_info(n,TensorProto.INT64,['batch','sequence'])
            for n in ['input_ids','attention_mask']+(['token_type_ids'] if segments else [])+(['position_ids'] if extra_input else [])]
    table=(np.arange(len(vocab)*dimension,dtype=np.float32).reshape(len(vocab),dimension)+1)/10
    init=numpy_helper.from_array(table,name='table')
    node=helper.make_node('Gather',['table','input_ids'],[output],axis=0)
    graph=helper.make_graph([node],'synthetic-token-encoder',inputs,
                           [helper.make_tensor_value_info(output,TensorProto.FLOAT,['batch','sequence',dimension])],[init])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=8)
    if external:
        onnx.save_model(model,str(folder/'model.onnx'),save_as_external_data=True,
                        all_tensors_to_one_file=True,location='weights.bin',size_threshold=0)
    else:
        onnx.save_model(model,str(folder/'model.onnx'))
    (folder/'context.md').write_text('Synthetic graph fixture, revision synthetic-1.\n'
                                    f'Generated context capacity: {context}; D={dimension}. Not a trained model.\n')
    processing={'pooling':'attention_mask_mean' if mean else 'cls','normalization':'none' if mean else 'l2',
                'passage_prefix':'policy ' if mean else '', 'passage_suffix':'',
                'query_prefix':'room ' if mean else '','query_suffix':'','context_limit':context}
    names=['model.onnx','tokenizer.json']+(['weights.bin'] if external else [])
    profile={'schema':'learning-embedding-model-1','model_id':folder.name,'revision':'synthetic-1',
             'model_dir':'.','graph':'model.onnx','tokenizer':'tokenizer.json',
             'files':{name:{'sha256':sha(folder/name),'bytes':(folder/name).stat().st_size} for name in names},
             'documentation':{'path':'context.md','sha256':sha(folder/'context.md'),'revision':'synthetic-1','max_context':context},
             'dimension':dimension,'inputs':[x.name for x in inputs if x.name!='position_ids'],
             'output':output,'tokens':{'pad':padding,'leading':lead,'trailing':tail,'type_ids':'tokenizer_type_ids' if segments else 'zeros','padding_side':'right'},
             'defaults':processing}
    profile_path=write_json(folder/'profile.json',profile)
    recipe={'schema':'learning-embedding-recipe-1','backend':'onnx-token-encoder-1',
            'profile':'profile.json','profile_sha256':sha(profile_path),
            'runtime':{'provider':'CPUExecutionProvider','precision':'float32','batch_size':2,
                       'intra_op_threads':1,'inter_op_threads':1},
            'processing':{},'chunking':{'version':'product-text-1.1','max_tokens':256}}
    recipe_path=write_json(folder/'recipe.json',recipe)
    write_json(folder/'generation.json',{'generator_sha256':sha(__file__),'onnx_version':onnx.__version__,
       'dimension':dimension,'context':context,'external':external,'output':output,
       'segments':segments,'leading':lead,'pad':padding,'files':profile['files']})
    return recipe_path
