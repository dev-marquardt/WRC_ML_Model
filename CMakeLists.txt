cmake_minimum_required(VERSION 4.4)
project(CFD_ML C)

set(CMAKE_C_STANDARD 11)

add_executable(CFD_ML main.c
        Model.h
        Model.c
        Model.c
        Model.c
        Model.c
        RawDataInput.h
        RawDataInput.c
        mathFunctions.h
        mathFunctions.c
        Model_IO.h
        Model_IO.c
        Model_IO.h)
