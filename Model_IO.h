//
// Created by ayden on 11/29/2026.
//

#ifndef CFD_ML_MODE_IO_H
#define CFD_ML_MODE_IO_H

#include "ModelNFL.h"
#include "RawDataInput.h"

void saveModel(const char *filePath, const Layer *network, int numLayers, const NormilizationFit *normFit);

void loadModel(const char *filePath, int *outNumLayers, NormilizationFit *outNormFit, Layer **outNetwork);

#endif //CFD_ML_MODE_IO_H
