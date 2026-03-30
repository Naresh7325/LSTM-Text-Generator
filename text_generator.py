

import numpy as np
import string
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np




with open("data.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

# LIMIT DATA (VERY IMPORTANT)
text = text[:50000]

# Remove punctuation
text = text.translate(str.maketrans('', '', string.punctuation))



words = text.split()

# Create sequences
seq_length = 5
sequences = []

for i in range(seq_length, len(words)):
    seq = words[i-seq_length:i+1]
    sequences.append(seq)

print("Total sequences:", len(sequences))



tokenizer = Tokenizer()
tokenizer.fit_on_texts(sequences)

sequences = tokenizer.texts_to_sequences(sequences)

vocab_size = len(tokenizer.word_index) + 1

sequences = np.array(sequences)

X = sequences[:, :-1]
y = sequences[:, -1]



model = Sequential()

model.add(Embedding(vocab_size, 50, input_length=X.shape[1]))
model.add(LSTM(100, return_sequences=True))
model.add(LSTM(100))
model.add(Dense(vocab_size, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')

model.summary()


model.fit(X, y, epochs=10, batch_size=128)



def generate_text(seed_text, next_words=10):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = token_list[-5:]
        token_list = np.array(token_list).reshape(1, -1)

        predicted = model.predict(token_list, verbose=0)

        # Use probability instead of argmax
        predicted_index = np.random.choice(len(predicted[0]), p=predicted[0])

        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                seed_text += " " + word
                break

    return seed_text


print("\nGenerated Text:")
print(generate_text("to be or not to", 10))