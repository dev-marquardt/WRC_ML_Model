//
// Created by ayden on 11/29/2026.
//

#include "ModelNFL.h"
#include "RawDataInput.h"

#include <stdio.h>
#include <stdlib.h>

// fwrite(); -> as binary
// fwrite(const void *ptr, size_t size, size_t count, FILE *stream)
// ptr = pointer to data to write; size = sizeof(); count = number of elements to write (1 int, arrary of ints);
// stream = file to write too
//
// Save the model data so can be loaded in at a later time
void saveModel(const char *filePath, const Layer *network, int numLayers, const NormilizationFit *normFit) {
    // create binary file to write the model to
    FILE *saveFile = fopen(filePath, "wb");

    // Write num layers to bin file first
    fwrite(&numLayers, sizeof(int), 1, saveFile);

    // Write the normalization information
    float *saveTrainingMean = (*normFit).trainingMean;
    float *saveTrainingStdev = (*normFit).trainingStdev;
    float saveTargetMean = (*normFit).targetMean;
    float saveTargetStdev = (*normFit).targetStdev;
    int saveNumDataCol = (*normFit).numDataCols;
    int saveNumRows = (*normFit).numRows;

    // write info to binary file
    fwrite(&saveTargetMean, sizeof(float), 1, saveFile);
    fwrite(&saveTargetStdev, sizeof(float), 1, saveFile);
    fwrite(&saveNumDataCol, sizeof(int), 1, saveFile);
    fwrite(&saveNumRows, sizeof(int), 1, saveFile);
    fwrite(&saveTrainingMean, sizeof(float), saveNumDataCol, saveFile);
    fwrite(&saveTrainingStdev, sizeof(float), saveNumDataCol, saveFile);

    // Write Model
    // Write each layers dimensions, weights and biases
    // skip outputs and deltas (runtime variables)

    // loop through each layer
    for (int l = 0; l < numLayers; l++) {
        int numInputs = network[l].numInputs;
        int numNeurons = network[l].numNeurons;

        int numWeights = numInputs*numNeurons;
        float *saveWeights = calloc(numWeights, sizeof(float));
        float *saveBiases = calloc(numNeurons, sizeof(float));
        saveWeights = network[l].weights;
        saveBiases = network[l].biases;

        // write info to binary file
        fwrite(&numInputs, sizeof(int), 1, saveFile);
        fwrite(&numNeurons, sizeof(int), 1, saveFile);
        fwrite(&saveWeights, sizeof(float), numWeights, saveFile);
        fwrite(&saveBiases, sizeof(float), numNeurons, saveFile);

        free(saveWeights);
        free(saveBiases);
    }

    // close file once all saved
    fclose(saveFile);
}


// load model from .bin file (must match input stream to the write stream set in the save model
void loadModel(char *filePath, int *outNumLayers, NormilizationFit *outNormFit, Layer *outNetwork) {
    // load in (open) binary output model file to read as binary
    FILE *readFile = fopen(filePath, "rb");

    // read numlayers from bin file to be used in later memory and output vars
    int numLayers = 0;
    fread(&numLayers, sizeof(int), 1, readFile);
    // save the input to the output var pointer
    // allows us to have multiple function output
    *outNumLayers = numLayers;

    // read normalization stats -> must be in the same order as the write process
    NormilizationFit normFit;
    fread(&normFit.targetMean, sizeof(float), 1, readFile);
    fread(&normFit.targetStdev, sizeof(float), 1, readFile);
    fread(&normFit.numDataCols, sizeof(int), 1, readFile);
    fread(&normFit.numRows, sizeof(int), 1, readFile);
    fread(&normFit.trainingMean, sizeof(float), normFit.numDataCols, readFile);
    fread(&normFit.trainingStdev, sizeof(float), normFit.numDataCols, readFile);
    *outNormFit = normFit;

    // read model weights and bias
    // must be in the same order as wrote.
    // from this will have a loaded model
    Layer *net = calloc(numLayers, sizeof(Layer));

}