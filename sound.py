from transformers import Wav2Vec2Processor,Wav2Vec2Model
import torch 
import numpy as np
import librosa
from sklearn.metrics.pairwise import cosine_similarity

model_name = 'facebook/wav2vec2-base-960h'

pre_processer=Wav2Vec2Processor.from_pretrained(model_name)
model=Wav2Vec2Model.from_pretrained(model_name)

def extract_embedding(path):
    audio,sr=librosa.load(path,sr=16000)
    inputs=pre_processer(audio=audio,sampling_rate=sr,padding=True,return_tensors='pt')

    with torch.no_grad():
        features=model(**inputs).last_hidden_state
    return features.squeeze().cpu().numpy()

def pad_to_truncate(features,target_size):

    current_size=features.shape[0]

    if current_size>=target_size:
        return features[:target_size,:]
    else:
        pad_size=target_size-current_size
        padding=np.zeros((pad_size,features.shape[1]))
        return np.vstack((features,padding))
    
emd1=pad_to_truncate(extract_embedding('harvard.wav'),300)
emd2=pad_to_truncate(extract_embedding('sample-audio.wav'),300)

vec1=emd1.mean(axis=0)
vec2=emd2.mean(axis=0)

similarity=cosine_similarity([vec1],[vec2])
print(similarity[0][0])