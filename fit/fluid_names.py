"""Shared display and lookup names. Model inputs keep their original identifiers."""
from functools import lru_cache

import CoolProp.CoolProp as CP


CHINESE = {
    '1-Butene': '1-丁烯', 'Acetone': '丙酮', 'Ammonia': '氨', 'Argon': '氩', 'Benzene': '苯',
    'CarbonDioxide': '二氧化碳', 'CarbonMonoxide': '一氧化碳', 'CarbonylSulfide': '羰基硫',
    'Chlorine': '氯', 'CycloHexane': '环己烷', 'CycloPropane': '环丙烷', 'Cyclopentane': '环戊烷',
    'Deuterium': '氘', 'DiethylEther': '乙醚', 'DimethylCarbonate': '碳酸二甲酯', 'DimethylEther': '二甲醚',
    'Ethane': '乙烷', 'Ethanol': '乙醇', 'EthylBenzene': '乙苯', 'Ethylene': '乙烯',
    'EthyleneOxide': '环氧乙烷', 'Fluorine': '氟', 'HeavyWater': '重水', 'Helium': '氦',
    'Hydrogen': '氢', 'HydrogenChloride': '氯化氢', 'HydrogenSulfide': '硫化氢', 'IsoButane': '异丁烷',
    'IsoButene': '异丁烯', 'Isopentane': '异戊烷', 'Krypton': '氪', 'Methane': '甲烷', 'Methanol': '甲醇',
    'Neon': '氖', 'Neopentane': '新戊烷', 'Nitrogen': '氮', 'NitrousOxide': '一氧化二氮',
    'OrthoDeuterium': '正氘', 'OrthoHydrogen': '正氢', 'Oxygen': '氧', 'ParaDeuterium': '仲氘',
    'ParaHydrogen': '仲氢', 'Propane': '丙烷', 'n-Propane': '丙烷', 'Propylene': '丙烯',
    'PropyleneGlycol': '丙二醇', 'Propyne': '丙炔', 'R134a': '1,1,1,2-四氟乙烷',
    'SulfurDioxide': '二氧化硫', 'SulfurHexafluoride': '六氟化硫', 'Tetrahydrofuran': '四氢呋喃',
    'Toluene': '甲苯', 'VinylChloride': '氯乙烯', 'Water': '水', 'Xenon': '氙',
    'cis-2-Butene': '顺-2-丁烯', 'trans-2-Butene': '反-2-丁烯', 'm-Xylene': '间二甲苯',
    'o-Xylene': '邻二甲苯', 'p-Xylene': '对二甲苯', 'n-Butane': '正丁烷', 'n-Decane': '正癸烷',
    'n-Dodecane': '正十二烷', 'n-Heptane': '正庚烷', 'n-Hexane': '正己烷', 'n-Nonane': '正壬烷',
    'n-Octane': '正辛烷', 'n-Pentane': '正戊烷', 'n-Undecane': '正十一烷',
}


@lru_cache(maxsize=None)
def search_terms(fluid):
    names = [fluid, CHINESE.get(fluid, '')]
    for field in ('CAS', 'aliases'):
        try:
            names.append(CP.get_fluid_param_string(fluid, field))
        except (ValueError, RuntimeError):
            pass
    return ' '.join(names).casefold()
