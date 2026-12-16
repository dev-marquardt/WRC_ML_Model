#include "ModelNFL.h"
#include "RawDataInput.h"
#include "Model_IO.h"

#include <stdio.h>
#include <stdlib.h>

static void runLoadModel(ModelState *state);
static void unloadModel(ModelState *state);
static void runTrainModel(ModelState *state);
static void runBenchmarkModel(ModelState *state);
static void runSaveModel(ModelState *state);
static void runPredictModel(ModelState *state);

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    // set up interface for the model to be used practically
    //int to hold control loop var -> treat as binary
    int i = 1;
    int usrChoice = -1;

    // model state holds info about loaded model and info about it
    // this strategy helps to keep things uniform throughout usage of program
    // setting it = {0} makes everything null
    ModelState neuralNetModel = {0};

    while (i != 0) {
        printf("\n--- Options ---\n");
        printf("1) Load Model\n");
        printf("2) Unload Model\n");
        printf("3) Train Model\n");
        printf("4) Benchmark Model\n");
        printf("5) Save Model\n");
        printf("6) Predict\n");
        printf("0) Exit\n");

        scanf("%d", &usrChoice);

        // facilitate user interface to desired function
        if (usrChoice ==1) {
            runLoadModel(&neuralNetModel);
        }
        else if (usrChoice == 2) {
            unloadModel(&neuralNetModel);
        }
        else if (usrChoice == 3) {
            runTrainModel(&neuralNetModel);
        }
        else if (usrChoice == 4) {
            runBenchmarkModel(&neuralNetModel);
        }
        else if (usrChoice == 5) {
            runSaveModel(&neuralNetModel);
        }
        else if (usrChoice == 6) {
            runPredictModel(&neuralNetModel);
        }
        // else if to end the program (exit program)
        else if (usrChoice == 0) {
            i = 0;

            if ((neuralNetModel).isLoaded == 1) {
                unloadModel(&neuralNetModel);
            }
        }
        else {

        }
    }

    return 0;
}

static void runTrainModel(ModelState *state) {
    // run unload model to make sure that there is no model data stuck in the struct
    if ((*state).isLoaded == 1) {
        unloadModel(state);
    }

    // 1) Load clean data from CSV file (refer to python scripts)
    const char *trainInputPath = "../PythonScripts_DataClean/trainInput.csv";
    const char *trainTargetPath = "../PythonScripts_DataClean/trainTarget.csv";

    printf("\n--- Training ---\n");
    printf("Loading Dataset\n");
    // set up datasets for injection into model
    Dataset trainData = loadData(trainInputPath, trainTargetPath);
    Dataset emptyValData = {0};

    // normolize the datasets
    NormilizationFit normFit = normalizeFit(&trainData, &emptyValData);
    applyNormalization(&trainData, &normFit);

    // Validate that the data was imported correctly -> problem with data breaks the model
    printf("Training Data: Rows: %d | Cols: %d\n",trainData.numRows, trainData.numCols);

    // Building the Neural network
    // network arr (Layer arr) is the model itself
    const int numLayers = 3;
    Layer *net = calloc(numLayers, sizeof(Layer));
    net[0] = createLayer(trainData.numCols, 64);
    net[1] = createLayer(64, 16);
    net[2] = createLayer(16, 1);

    // Training the network
    const int numEpochs = 500;
    const float learningRate = 0.015f;
    trainNetwork(net, numLayers, numEpochs, &trainData, learningRate);

    // Update the ModelState struct which is used in the user program -> does not effect the model
    (*state).numLayers = numLayers;
    (*state).normFit = normFit;
    (*state).network = net;
    (*state).isLoaded = 1;

    // clean the dataset vars from memory (prevents data leaks later on)
    freeDataset(&trainData);
}

static void runLoadModel(ModelState *state) {
    if ((*state).isLoaded == 1) {
        printf("Model Already Loaded\n");
        return;
    }

    loadModel("../temp.bin", &(*state).numLayers, &(*state).normFit, &(*state).network);

    // set  isLoaded in state for later use. Let user know model was loaded
    (*state).isLoaded = 1;
    printf("Model Loaded\n");
}

static void unloadModel(ModelState *state) {
    // check is model is loaded
    if ((*state).isLoaded == 1) {
        // is model is loaded run cleaning functions to remove them
        freeLayer((*state).network, (*state).numLayers);
        free((*state).network);
        freeNormilizationFit(&(*state).normFit);

        // set ModelState vars to 0 or null for use in another model loading
        (*state).network = NULL;
        (*state).numLayers = 0;
        (*state).isLoaded = 0;
    }
    else {
        printf("No Model Loaded\n");
    }
}

static void runSaveModel(ModelState *state) {
    if ((*state).isLoaded == 0) {
        printf("No Model Loaded\n");
        return;
    }
    saveModel("../temp.bin", (*state).network, (*state).numLayers, &(*state).normFit);
}

static void runBenchmarkModel(ModelState *state) {
    // check to make sure there is a loaded model
    if ((*state).isLoaded != 1) {
        printf("No Model Loaded, Please load or train a model to run benchmark\n");
        return;
    }

    // set up the test data to be used
    const char *testInputPath = "../PythonScripts_DataClean/trainInput.csv";
    const char *testTargetPath = "../PythonScripts_DataClean/trainTarget.csv";

    Dataset testData = loadData(testInputPath, testTargetPath);

    // apply model normalization to the test data -> ccreates seamless outputs with less error
    applyNormalization(&testData, &(*state).normFit);

    // show how much data rows are to be tested
    printf("\n--- Benchmark ---\n");
    printf("Test Data: Rows: %d | Cols: %d\n",testData.numRows, testData.numCols);

    // Test Model -> Test data loaded and is from 2026 (this curr year)
    benchmarkNetwork((*state).network, (*state).numLayers, &testData, &(*state).normFit);

    // clean up test data from memory
    freeDataset(&testData);
}

static void runPredictModel(ModelState *state) {
    if ((*state).isLoaded != 1) {
        printf("No Model Loaded, Please load or train a model to run prediction\n");
        return;
    }

    int numCols = (*state).normFit.numDataCols;
    float *inputs = calloc(numCols, sizeof(float));

    printf("\n--- Prediction ---\n");
    printf("Enter %d input values:\n", numCols);
    for (int j = 0; j < numCols; j++) {
        scanf("%f", &inputs[j]);
        if ((*state).normFit.trainingStdev[j] != 0.0f) {
            inputs[j] = (inputs[j] - (*state).normFit.trainingMean[j]) / (*state).normFit.trainingStdev[j];
        }
    }

    float normPred = Predict((*state).network, (*state).numLayers, inputs);
    float pred = unNormalize(normPred, (*state).normFit.targetMean, (*state).normFit.targetStdev);

    printf("Predicted Output: %.4f\n", pred);

    free(inputs);
}