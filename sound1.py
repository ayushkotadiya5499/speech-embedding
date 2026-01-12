from transformers import Wav2Vec2Model,Wav2Vec2Processor
import torch
import numpy as np
import librosa
from sklearn.metrics.pairwise import cosine_similarity

model_name = 'facebook/wav2vec2-base-960h'

pre_processer=Wav2Vec2Processor.from_pretrained(model_name)
model=Wav2Vec2Model.from_pretrained(model_name)

def extract_embedding(path):

    audio,sr=librosa.load(path=path,sr=16000)
    inputs=pre_processer(audio=audio,padding=True,return_tensors='pt',sampling_rate=sr)

    with torch.no_grad():

        features=model(**inputs).last_hidden_state
    return features.squeeze().cpu().numpy()


def pad_to_truncate(features,targert_size):

    current_size=features.shape[0]

    if current_size>targert_size:
        return features[:targert_size,:]
    else:
        pad_require=targert_size-current_size
        padding=np.zeros((pad_require,features.shape[1]))
        return np.vstack((padding,features))
    
emd1=pad_to_truncate(extract_embedding('harvard.wav'),300)
emd2=pad_to_truncate(extract_embedding('sample-audio.wav'),300)
emd3=pad_to_truncate(extract_embedding('audio.wav'),300)
emd4=pad_to_truncate(extract_embedding('sample-3s.wav'),300)
emd5=pad_to_truncate(extract_embedding('speech.wav'),300)
emd6=pad_to_truncate(extract_embedding('sample-audio.wav'),300)

vec1=emd1.mean(axis=0)
vec2=emd2.mean(axis=0) 
vec3=emd3.mean(axis=0)
vec4=emd4.mean(axis=0)  
vec5=emd5.mean(axis=0)
vec6=emd6.mean(axis=0)

result=cosine_similarity([vec3],[vec2])
print(result[0][0])