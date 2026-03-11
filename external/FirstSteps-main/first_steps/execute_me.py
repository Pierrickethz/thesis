"""Compute the voltage of teh powerlines."""

import os, sys
from dataclasses import dataclass


@dataclass
class Conductor:
    x: float
    y: float
    U: float
    I: float


powerlines = [
    Conductor(x=-13.0, y=0.0, U=1000.0, I=10000.0),
    Conductor(x=-0.0, y=10.0, U=1000.0, I=10000.0),
    Conductor(x=13.0, y=0.0, I=10000.0),
]


def main():
    print(",".join(line.U for line in powerlines))


if __name__ == "__main__":
    main()
