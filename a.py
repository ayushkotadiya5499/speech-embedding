from transformers import Wav2Vec2Model,Wav2Vec2Processor
import torch
import librosa
import numpy as np
import warnings
warnings.filterwarnings('ignore')

model_name = 'facebook/wav2vec2-base-960h'

pre_processer=Wav2Vec2Processor.from_pretrained(model_name)
model=Wav2Vec2Model.from_pretrained(model_name)


path='harvard.wav'

audio,sr=librosa.load(path=path,sr=16000)


inputs=pre_processer(audio=audio,sampling_rate=sr,return_tensors='pt',padding=True)

with torch.no_grad():

    features=model(**inputs).last_hidden_state

np_features=features.squeeze().cpu().numpy()

print(np_features.shape)

print(np_features)


def pad_to_trancate(features,target_size):

    current_size=features.shape[0]

    if current_size>target_size:
        return features[:target_size,:]
    
    else:
        pad_with=target_size-current_size
        padding=np.zeros((pad_with,features.shape[1]))
        return np.vstack((features,padding))
    
