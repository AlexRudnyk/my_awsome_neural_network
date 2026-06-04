import numpy as np
import matplotlib.pyplot as plt
import scipy.special

class neuralNetwork:
    def __init__(self, inputNodes, hiddenNodes, outputNodes, learningRate):
        self.inodes = inputNodes
        self.hnodes = hiddenNodes
        self.onodes = outputNodes
        self.lr = learningRate
        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5), (self.hnodes, self.inodes))
        self.who = np.random.normal(0.0, pow(self.onodes, -0.5), (self.onodes, self.hnodes))
        self.activation_function = lambda x: scipy.special.expit(x)

    def train(self, inputs_list, targets_list):
        # преобразовать список входных значений в двухмерный массив 
        inputs = np.array(inputs_list, ndmin=2).T
        targets = np.array(targets_list, ndmin=2).T

        # рассчитать входящие сигналы для скрытого слоя 
        hidden_inputs = np.dot(self.wih, inputs)

        # рассчитать исходящие сигналы для скрытого слоя 
        hidden_outputs = self.activation_function(hidden_inputs)

        # рассчитать входящие сигналы для выходного слоя 
        final_inputs = np.dot(self.who, hidden_outputs)

        # рассчитать исходящие сигналы для выходного слоя 
        final_outputs = self.activation_function(final_inputs)

        # ошибки выходного слоя = (целевое значение - фактическое значение) 
        output_errors = targets - final_outputs

        # ошибки скрытого слоя - это ошибки output_errors, распределенные пропорционально весовым коэффициентам связей и рекомбинированные на скрытых узлах 
        hidden_errors = np.dot(self.who.T, output_errors)

        # обновить весовые коэффициенты для связей между скрытым и выходным слоями
        self.who += self.lr * np.dot((output_errors * final_outputs * (1.0 - final_outputs)), np.transpose (hidden_outputs))

        # обновить весовые коэффициенты для связей между входным и скрытым слоями
        self.wih += self.lr * np.dot((hidden_errors * hidden_outputs * (1.0 - hidden_outputs)), np.transpose(inputs))

    def query(self, inputs_list):
        inputs = np.array(inputs_list, ndmin=2).T

        # рассчитать входящие сигналы для скрытого слоя 
        hidden_inputs = np.dot(self.wih, inputs)

        # рассчитать исходящие сигналы для скрытого слоя 
        hidden_outputs = self.activation_function(hidden_inputs)

        # рассчитать входящие сигналы для выходного слоя 
        final_inputs = np.dot(self.who, hidden_outputs)

        # рассчитать исходящие сигналы для выходного слоя 
        final_outputs = self.activation_function(final_inputs)
        # print(final_outputs)
        return final_outputs
    
input_nodes = 784
hidden_nodes = 200
output_nodes = 10
learning_rate = 0.1

n = neuralNetwork(input_nodes, hidden_nodes, output_nodes, learning_rate)

training_data_file = open("mnist_dataset/mnist_train.csv", 'r')
training_data_list = training_data_file.readlines()
training_data_file.close()

epochs = 5

for e in range(epochs):
# перебрать все записи в тренировочном наборе данных
    for record in training_data_list:
        # получить список значений, используя символы запятой (1,1) в качестве разделителей
        all_values = record.split(',')

        # масштабировать и сместить входные значения
        inputs = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01

        # создать целевые выходные значения (все равны 0,01, за исключением желаемого маркерного значения, равного 0,99) 
        targets = np.zeros(output_nodes) + 0.01

        # all_values[0] - целевое маркерное значение для данной записи 
        targets[int(all_values[0])] = 0.99

        n.train(inputs, targets)

test_data_file = open("mnist_dataset/mnist_test.csv", 'r')
test_data_list = test_data_file.readlines()
test_data_file.close()

# all_test_values = test_data_list[4].split(',')
# print(all_test_values[0])

# query_number_array = np.asarray(all_test_values[1:], dtype=float)

# test_image_array = query_number_array.reshape((28,28))

# plt.imshow(test_image_array, cmap='Grays', interpolation='None')
# plt.show()

# n.query((query_number_array / 255.0 * 0.99) + 0.01)

scorecard = 0

for record in test_data_list:
    # получить список значений из записи, используя символы запятой (',') в качестве разделителей
    all_values = record.split(',')

    # правильный ответ - первое значение 
    correct_label = int(all_values[0]) 
    # print(correct_label, "истинный маркер")

    # масштабировать и сместить входные значения
    inputs = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01

    # опрос сети
    outputs = n.query(inputs)

    # индекс наибольшего значения является маркерным значением 
    label = np.argmax(outputs)
    # print(label, "ответ сети")

    # присоединить оценку ответа сети к концу списка 
    if (label == correct_label) :
        scorecard += 1

print(f'правильных ответов {scorecard} из {len(test_data_list)}')
print(f'точность сети {scorecard / len(test_data_list)}')