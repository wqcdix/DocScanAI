import numpy as np, tflite, flatbuffers, os
z=np.load('trained/custom_hog_svm_aug.npz')
W=z['W'].astype('<f4')
b=z['b'].astype('<f4')
print('weights',W.shape,b.shape)
builder=flatbuffers.Builder(1024)

def vec_int(vals):
    tflite.TensorStartShapeVector(builder, len(vals))
    for v in reversed(list(vals)): builder.PrependInt32(int(v))
    return builder.EndVector()

def vec_u32(vals, startfn):
    startfn(builder, len(vals))
    for v in reversed(list(vals)): builder.PrependUint32(int(v))
    return builder.EndVector()

def vec_offsets(vals, startfn):
    startfn(builder, len(vals))
    for v in reversed(vals): builder.PrependUOffsetTRelative(v)
    return builder.EndVector()

def make_buffer(data=None):
    if data is not None:
        d=builder.CreateByteVector(data)
        tflite.BufferStart(builder); tflite.BufferAddData(builder,d)
    else:
        tflite.BufferStart(builder)
    return tflite.BufferEnd(builder)

# buffers 0 empty, 1 weights, 2 bias
buf0=make_buffer()
buf1=make_buffer(W.tobytes(order='C'))
buf2=make_buffer(b.tobytes(order='C'))

# tensors
def make_tensor(name, shape, buffer_index):
    n=builder.CreateString(name)
    sh=vec_int(shape)
    tflite.TensorStart(builder)
    tflite.TensorAddShape(builder,sh)
    tflite.TensorAddType(builder,tflite.TensorType.FLOAT32)
    tflite.TensorAddBuffer(builder,buffer_index)
    tflite.TensorAddName(builder,n)
    return tflite.TensorEnd(builder)

T0=make_tensor('input_features',[1,W.shape[1]],0)
T1=make_tensor('classifier_weights',[W.shape[0],W.shape[1]],1)
T2=make_tensor('classifier_bias',[W.shape[0]],2)
T3=make_tensor('logits',[1,W.shape[0]],0)
T4=make_tensor('probabilities',[1,W.shape[0]],0)

# options
# FC none activation, keep dims false
tflite.FullyConnectedOptionsStart(builder)
tflite.FullyConnectedOptionsAddFusedActivationFunction(builder,tflite.ActivationFunctionType.NONE)
tflite.FullyConnectedOptionsAddKeepNumDims(builder,False)
fc_opts=tflite.FullyConnectedOptionsEnd(builder)
tflite.SoftmaxOptionsStart(builder);tflite.SoftmaxOptionsAddBeta(builder,1.0);sm_opts=tflite.SoftmaxOptionsEnd(builder)

def op_inputs(vals):
    tflite.OperatorStartInputsVector(builder,len(vals))
    for v in reversed(vals): builder.PrependInt32(v)
    return builder.EndVector()
def op_outputs(vals):
    tflite.OperatorStartOutputsVector(builder,len(vals))
    for v in reversed(vals): builder.PrependInt32(v)
    return builder.EndVector()
# FC
in0=op_inputs([0,1,2]);out0=op_outputs([3])
tflite.OperatorStart(builder);tflite.OperatorAddOpcodeIndex(builder,0);tflite.OperatorAddInputs(builder,in0);tflite.OperatorAddOutputs(builder,out0);tflite.OperatorAddBuiltinOptionsType(builder,tflite.BuiltinOptions.FullyConnectedOptions);tflite.OperatorAddBuiltinOptions(builder,fc_opts);OP0=tflite.OperatorEnd(builder)
# softmax
in1=op_inputs([3]);out1=op_outputs([4])
tflite.OperatorStart(builder);tflite.OperatorAddOpcodeIndex(builder,1);tflite.OperatorAddInputs(builder,in1);tflite.OperatorAddOutputs(builder,out1);tflite.OperatorAddBuiltinOptionsType(builder,tflite.BuiltinOptions.SoftmaxOptions);tflite.OperatorAddBuiltinOptions(builder,sm_opts);OP1=tflite.OperatorEnd(builder)

# operator codes
tflite.OperatorCodeStart(builder);tflite.OperatorCodeAddBuiltinCode(builder,tflite.BuiltinOperator.FULLY_CONNECTED);tflite.OperatorCodeAddDeprecatedBuiltinCode(builder,tflite.BuiltinOperator.FULLY_CONNECTED);tflite.OperatorCodeAddVersion(builder,1);OC0=tflite.OperatorCodeEnd(builder)
tflite.OperatorCodeStart(builder);tflite.OperatorCodeAddBuiltinCode(builder,tflite.BuiltinOperator.SOFTMAX);tflite.OperatorCodeAddDeprecatedBuiltinCode(builder,tflite.BuiltinOperator.SOFTMAX);tflite.OperatorCodeAddVersion(builder,1);OC1=tflite.OperatorCodeEnd(builder)

# subgraph vecs
# Need tensor vector manually with SubGraph start
tflite.SubGraphStartTensorsVector(builder,5)
for x in [T4,T3,T2,T1,T0]: builder.PrependUOffsetTRelative(x)
tensors_vec=builder.EndVector()
tflite.SubGraphStartInputsVector(builder,1);builder.PrependInt32(0);sg_in=builder.EndVector()
tflite.SubGraphStartOutputsVector(builder,1);builder.PrependInt32(4);sg_out=builder.EndVector()
tflite.SubGraphStartOperatorsVector(builder,2);builder.PrependUOffsetTRelative(OP1);builder.PrependUOffsetTRelative(OP0);ops_vec=builder.EndVector()
sg_name=builder.CreateString('document_classifier')
tflite.SubGraphStart(builder);tflite.SubGraphAddTensors(builder,tensors_vec);tflite.SubGraphAddInputs(builder,sg_in);tflite.SubGraphAddOutputs(builder,sg_out);tflite.SubGraphAddOperators(builder,ops_vec);tflite.SubGraphAddName(builder,sg_name);SG=tflite.SubGraphEnd(builder)
# model vectors
tflite.ModelStartOperatorCodesVector(builder,2);builder.PrependUOffsetTRelative(OC1);builder.PrependUOffsetTRelative(OC0);oc_vec=builder.EndVector()
tflite.ModelStartSubgraphsVector(builder,1);builder.PrependUOffsetTRelative(SG);sg_vec=builder.EndVector()
tflite.ModelStartBuffersVector(builder,3);builder.PrependUOffsetTRelative(buf2);builder.PrependUOffsetTRelative(buf1);builder.PrependUOffsetTRelative(buf0);buf_vec=builder.EndVector()
desc=builder.CreateString('Document type classifier trained on supplied dataset')
tflite.ModelStart(builder);tflite.ModelAddVersion(builder,3);tflite.ModelAddOperatorCodes(builder,oc_vec);tflite.ModelAddSubgraphs(builder,sg_vec);tflite.ModelAddDescription(builder,desc);tflite.ModelAddBuffers(builder,buf_vec);model=tflite.ModelEnd(builder)
builder.Finish(model,file_identifier=b'TFL3')
out=bytes(builder.Output())
open('trained/document_classifier.tflite','wb').write(out)
print('size',len(out),out[:8])
# parse
m=tflite.Model.GetRootAs(out,0)
print('version',m.Version(),'subgraphs',m.SubgraphsLength(),'ops',m.OperatorCodesLength(),'bufs',m.BuffersLength())
sg=m.Subgraphs(0);print('tensors',sg.TensorsLength(),'operators',sg.OperatorsLength())
for i in range(sg.TensorsLength()):
 t=sg.Tensors(i); print(i,t.Name(),t.ShapeAsNumpy(),t.Buffer())
