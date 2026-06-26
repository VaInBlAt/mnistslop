import numpy as np
import matplotlib.pyplot as plt # type: ignore
from func import load_dataset

images, labels = load_dataset()
amount_of_hidden = 20
weights_input_to_hidden = np.random.uniform(-0.5, 0.5, (amount_of_hidden, 784))#матрица случайная
weights_hidden_to_output = np.random.uniform(-0.5, 0.5, (10, amount_of_hidden))#матрица случайная

bias_input_to_hidden = np.zeros((amount_of_hidden, 1))
bias_hidden_to_output = np.zeros((10, 1))

epochs = 10
e_loss, e_correct = 0, 0
learning_rate = 0.01

for epoch in range(1, epochs+1):
    print(f"Epoch the {epoch}")

    for image, label in zip(images, labels):
        image = np.reshape(image, (-1, 1))
        label = np.reshape(label, (-1, 1))

        hidden_raw = bias_input_to_hidden + weights_input_to_hidden @ image
        hidden = 1 / (1 + np.exp(-hidden_raw))

        output_raw = bias_hidden_to_output + weights_hidden_to_output @ hidden
        output = 1 / (1 + np.exp(-output_raw))

        e_loss += 1 / len(output) * np.sum((output - label) ** 2, axis=0)
        e_correct += int(np.argmax(output) == np.argmax(label))

        delta_output = output - label
        weights_hidden_to_output += -learning_rate * delta_output @ np.transpose(hidden)
        bias_hidden_to_output += -learning_rate * delta_output

        delta_hidden = np.transpose(weights_hidden_to_output) @ delta_output * (hidden * (1 - hidden))
        weights_input_to_hidden += -learning_rate * delta_hidden @ np.transpose(image)
        bias_input_to_hidden += -learning_rate * delta_hidden


    # print some debug info between epochs
    print(f"Loss: {round((e_loss[0] / images.shape[0]) * 100, 3)}%")
    print(f"Accuracy: {round((e_correct / images.shape[0]) * 100, 3)}%")
    print('-'*42)
    e_loss = 0
    e_correct = 0

    # ========== ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ==========
'''
def visualize_predictions(images, labels, weights_input_to_hidden, 
                          weights_hidden_to_output, bias_input_to_hidden, 
                          bias_hidden_to_output, num_examples=100):
    """
    Показывает картинки и что нейросеть о них думает
    num_examples - сколько примеров показать (по умолчанию 16)
    """
    
    # Выбираем случайные картинки из датасета
    indices = np.random.choice(len(images), num_examples, replace=False)
    
    # Создаем сетку для отображения (4x4 или 5x4)
    cols = 6
    rows = (num_examples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(3, 3*rows))
    axes = axes.flatten()  # Упрощаем доступ к подграфикам
    
    correct_count = 0
    
    for idx, ax in enumerate(axes):
        if idx >= num_examples:
            ax.axis('off')
            continue
            
        # Берем картинку и метку
        image = images[indices[idx]]
        true_label = np.argmax(labels[indices[idx]])
        
        # Прогоняем через нейросеть (forward pass)
        img_reshaped = np.reshape(image, (-1, 1))
        
        hidden_raw = bias_input_to_hidden + weights_input_to_hidden @ img_reshaped
        hidden = 1 / (1 + np.exp(-hidden_raw))
        
        output_raw = bias_hidden_to_output + weights_hidden_to_output @ hidden
        output = 1 / (1 + np.exp(-output_raw))
        
        predicted_label = np.argmax(output)
        
        # Проверяем, правильно ли распознано
        is_correct = (predicted_label == true_label)
        if is_correct:
            correct_count += 1
        
        # Рисуем картинку
        ax.imshow(image.reshape(28, 28), cmap='gray')
        
        # Настраиваем цвет заголовка
        color = 'green' if is_correct else 'red'
        
        # Показываем результат
        ax.set_title(f'{true_label}\n{predicted_label}', 
                     color=color, fontsize=10)
        ax.axis('off')
    
    # Скрываем лишние подграфики
    for idx in range(num_examples, len(axes)):
        axes[idx].axis('off')
    
    # Общая статистика
    accuracy = (correct_count / num_examples) * 100
    fig.suptitle(f'Результаты распознавания на {num_examples} примерах\n'
                 f'Правильно: {correct_count}/{num_examples} ({accuracy:.1f}%)', 
                 fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def show_single_prediction(image, true_label, weights_input_to_hidden,
                          weights_hidden_to_output, bias_input_to_hidden,
                          bias_hidden_to_output):
    """
    Показывает одну картинку и вероятности для каждой цифры (0-9)
    """
    
    # Forward pass
    img_reshaped = np.reshape(image, (-1, 1))
    
    hidden_raw = bias_input_to_hidden + weights_input_to_hidden @ img_reshaped
    hidden = 1 / (1 + np.exp(-hidden_raw))
    
    output_raw = bias_hidden_to_output + weights_hidden_to_output @ hidden
    output = 1 / (1 + np.exp(-output_raw))
    
    predicted_label = np.argmax(output)
    probabilities = output.flatten() * 100
    
    # Создаем два графика рядом
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Левый график - картинка
    ax1.imshow(image.reshape(28, 28), cmap='gray')
    color = 'green' if predicted_label == true_label else 'red'
    ax1.set_title(f'Цифра: {true_label}\nНейросеть думает: {predicted_label}', 
                  color=color, fontsize=12)
    ax1.axis('off')
    
    # Правый график - вероятности для каждой цифры
    bars = ax2.bar(range(10), probabilities, color='steelblue')
    # Красим предсказанную цифру в красный
    bars[predicted_label].set_color('red')
    # Красим правильную цифру (если отличается) в зеленый
    if predicted_label != true_label:
        bars[true_label].set_color('green')
    
    ax2.set_xlabel('Цифра')
    ax2.set_ylabel('Уверенность (%)')
    ax2.set_title('Что думает нейросеть о каждой цифре')
    ax2.set_xticks(range(10))
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    
    # Добавляем значения на столбцы
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        if prob > 5:  # Показываем только заметные значения
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{prob:.0f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()


# ========== ЗАПУСК ВИЗУАЛИЗАЦИЙ ==========

print("\n" + "="*50)
print("ЗАПУСК ВИЗУАЛИЗАЦИИ РЕЗУЛЬТАТОВ")
print("="*50 + "\n")

# Показываем сетку с 16 случайными картинками
visualize_predictions(images, labels, weights_input_to_hidden,
                     weights_hidden_to_output, bias_input_to_hidden,
                     bias_hidden_to_output, num_examples=100)

# Показываем подробный разбор одной картинки
print("А теперь подробно разберем одну случайную картинку:")
random_idx = np.random.randint(len(images))
show_single_prediction(images[random_idx], np.argmax(labels[random_idx]),
                      weights_input_to_hidden, weights_hidden_to_output,
                      bias_input_to_hidden, bias_hidden_to_output)

'''