import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Lambda
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import skipgrams
from tensorflow.keras.preprocessing.sequence import make_sampling_table
import tensorflow.keras.backend as K

# ------------------------------------
# a. Data Preparation
# ------------------------------------
corpus = [
    "the quick brown fox jumped over the lazy dog",
    "I love deep learning and natural language processing",
    "word embeddings capture semantic meaning of words",
    "CBOW model predicts target word from context words"
]

# Tokenize the text
tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)
word2id = tokenizer.word_index
id2word = {v: k for k, v in word2id.items()}

vocab_size = len(word2id) + 1  # +1 for padding

print("Vocabulary Size:", vocab_size)
print("Word Index Mapping:", word2id)

# Convert corpus to word IDs
sequences = tokenizer.texts_to_sequences(corpus)
data = [word for sentence in sequences for word in sentence]

# ------------------------------------
# b. Generate Training Data
# ------------------------------------
window_size = 2  # context window
sampling_table = make_sampling_table(vocab_size)
pairs, labels = skipgrams(
    sequence=data,
    vocabulary_size=vocab_size,
    window_size=window_size,
    sampling_table=sampling_table
)

print("\nSample pairs (context, target):", pairs[:5])
print("Sample labels:", labels[:5])

# Separate target and context
targets, contexts = zip(*pairs)
targets = np.array(targets, dtype="int32")
contexts = np.array(contexts, dtype="int32")
labels = np.array(labels, dtype="int32")

# ------------------------------------
# c. Define & Train the Model
# ------------------------------------
embedding_dim = 50

# CBOW model architecture
input_target = np.expand_dims(targets, axis=1)
input_context = np.expand_dims(contexts, axis=1)

model = Sequential()
model.add(Embedding(vocab_size, embedding_dim, input_length=1, name='embedding'))
model.add(Lambda(lambda x: K.mean(x, axis=1), output_shape=(embedding_dim,)))
model.add(Dense(vocab_size, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')

print("\nModel Summary:")
model.summary()

# Train the model
history = model.fit(
    input_target,
    contexts,
    epochs=30,
    batch_size=128,
    verbose=1
)

# ------------------------------------
# d. Output / Evaluation
# ------------------------------------

# Extract the learned word embeddings
embeddings = model.get_layer('embedding').get_weights()[0]

print("\nWord Embeddings shape:", embeddings.shape)
print("\nEmbedding vector for 'deep':")
print(embeddings[word2id['deep']])

# Test: Find most similar words (cosine similarity)
def most_similar(word, top_n=5):
    if word not in word2id:
        print("Word not in vocabulary.")
        return
    target_vec = embeddings[word2id[word]]
    sims = np.dot(embeddings, target_vec) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(target_vec))
    sim_ids = sims.argsort()[-top_n-1:][::-1]
    similar_words = [id2word[i] for i in sim_ids if i in id2word and i != word2id[word]]
    return similar_words[:top_n]

print("\nMost similar words to 'deep':", most_similar('deep'))