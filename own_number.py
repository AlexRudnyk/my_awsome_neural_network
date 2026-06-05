from neural_network import neuralNetwork
import numpy as np
import imageio.v3
import glob

input_nodes = 784
hidden_nodes = 100
output_nodes = 10
learning_rate = 0.1

n = neuralNetwork(input_nodes, hidden_nodes, output_nodes, learning_rate)

# training_data_file = open("mnist_dataset/mnist_train.csv", 'r')
# training_data_list = training_data_file.readlines()
# training_data_file.close()

# epochs = 10

# for e in range(epochs):
#     print(f"Идет обучение. Эпоха {e+1}/{epochs}")
#     # перебрать все записи в тренировочном наборе данных
#     for record in training_data_list:
#         # получить список значений, используя символы запятой (1,1) в качестве разделителей
#         all_values = record.split(',')

#         # масштабировать и сместить входные значения
#         inputs = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01

#         # создать целевые выходные значения (все равны 0,01, за исключением желаемого маркерного значения, равного 0,99) 
#         targets = np.zeros(output_nodes) + 0.01

#         # all_values[0] - целевое маркерное значение для данной записи 
#         targets[int(all_values[0])] = 0.99

#         n.train(inputs, targets)

# np.save('wih.npy', n.wih)
# np.save('who.npy', n.who)

our_own_dataset = []

# load the png image data as test data set
for image_file_name in glob.glob('own_images/*.png'):
    
    # use the filename to set the correct label
    label = int(image_file_name[-5])
    print('Правильный ответ', label)
    
    # load image data from png files into an array
    img_array = imageio.v3.imread(image_file_name, mode='F')
    
    # reshape from 28x28 to list of 784 values, invert values
    img_data = 255.0 - img_array.reshape(784)
    
    # then scale data to range from 0.01 to 1.0
    img_data = (img_data / 255.0 * 0.99) + 0.01
    
    # append label and image data  to test data set
    record = np.append(label,img_data)
    our_own_dataset.append(record)

# record to test
item = 0

# data is remaining values
inputs = our_own_dataset[item][1:]

# query the network
outputs = n.query(inputs)

# the index of the highest value corresponds to the label
label = np.argmax(outputs)
print("Нейросеть говорит", label)