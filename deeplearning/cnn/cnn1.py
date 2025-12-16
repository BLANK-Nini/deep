import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix

train=pd.read_csv("sign_mnist_train.csv")
test=pd.read_csv("sign_mnist_test.csv")

num_classes=max(train['label'].max(),test['label'].max())+1

x_train=train.drop(columns='label').values.reshape(-1,28,28,1)/255.0
y_train=to_categorical(train['label'],num_classes)
x_test=test.drop(columns='label').values.reshape(-1,28,28,1)/255.0
y_test=to_categorical(test['label'],num_classes)

model = Sequential([
    Conv2D(32,(3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2,2),
    Conv2D(64,(3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128,activation='relu'),
    Dense(num_classes,activation='softmax')
])

model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

history=model.fit(x_train,y_train,validation_split=0.2, epochs=10, batch_size=64)

plt.plot(history.history['accuracy'],label='train')
plt.plot(history.history['val_accuracy'],label='val')
plt.show()

acc=model.evaluate(x_test,y_test,verbose=0)[1]*100
print("accuracy:",acc)

y_pred=np.argmax(model.predict(x_test),axis=1)
y_true=np.argmax(y_test,axis=1)
cm=confusion_matix(y_true,y_pred)
plt.imshow(cm, cmap='blues')
plt.show()
