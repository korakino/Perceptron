Main: ./src/main.c perceptron.o dataset.o mlp.o

	gcc -g ./src/main.c ./output/perceptron.o ./output/dataset.o ./output/mlp.o -o ./output/main -Wall -Wextra -lm


dataset.o: ./src/dataset.c ./Include/dataset.h
	gcc -g -Wall -Wextra ./src/dataset.c -c -o ./output/dataset.o

perceptron.o: ./src/perceptron.c ./Include/perceptron.h
	gcc -g -Wall -Wextra ./src/perceptron.c -c -o ./output/perceptron.o

mlp.o: ./src/mlp.c ./Include/mlp.h
	gcc -g -Wall -Wextra ./src/mlp.c -c -o ./output/mlp.o


clean:
	rm -f ./output/*