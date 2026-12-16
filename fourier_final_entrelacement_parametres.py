import matplotlib.pyplot as plt
import numpy as np
import random
    

'''

    Nicolas RAPIN

    CEA LIST 06/10/2025

    LICENCE Apache License 2.0
    
    Transformée de Fourier Dicrète Rapide par Entrelacement de Paramètres 
    
    (et calcul à la volée de la permutation des composantes de l'entrée - sans calcul préalable des nombres binaires miroirs).

    voir aussi : https://www.researchgate.net/publication/419418363_A_Discrete_Fast_Fourier_Transform_Algorithm_Based_on_Parameters_Interleaving
    
    Basée sur le théorème diviser pour régner (avec card(s) = N = 2**K):
    
        tf[n]     = tfp[n] + factor * tfi[n]
        tf[n+N/2] = tfp[n] - factor * tfi[n] 
    
        où tfp désigne la transformée des valeurs d'indices pairs et tfi désigne la transformée des valeurs d'indices impairs:
    
            tfp = TF(s(range(0,N//2,2)) = TF((s[0],s[2],...))
            
            tfi = TF(s(range(1,N//2,2)) = TF((s[1],s[3],...))

    Principe de cet algo: on "parallélise" deux encodages de "ranges" avec les paramètres d'appel de la fonction :
    
        leaf, oe_first, step, deepness, symmetric, N 
    
   
            les paramètres leaf et N permettent d'encoder les zones de calculs
            
                la tf paire est calculée de leaf à leaf + N // 2 -1 i.e. sur le range(leaf,N//2)
                
                la tf impaire à droite de leaf + N // 2 à leaf + N -1 i.e. sur le range(leaf+N//2, N)
                
            les paramètres oe_first,N,step permettent de dénoter les indices (par rapport au vecteur s d'origine)
            
            des sous-vecteurs sub_s de s à transformer i.e. sub_s = s([range(oe_first,N,step)])       
    
    Quand N == 1 (i.e. feuille atteinte)
    
        On est sur un sous-vecteur sub_s = s([range(oe_first,N,step)]) de s de taille 1 ... dont la TF de sub_s est lui-même
        
        Ainsi [range(oe_first,N,step)] = [oe_first] et donc sub_s = (s[oe_first])   (vecteur à une seule composante)
        
        Par ailleurs leaf est l'indice où calculer cette TF de taille 1
        
        De sorte qu'il suffit de permuter les valeurs située en leaf et en oe_first
        
        Mais une seule fois pour ne pas "refaire la permutation symmétrique"      
    
'''


def TFD_rec_entrelacement_parametres(s, leaf, oe_first, step, deepness, symmetric, N, d):
    
    if (N == 1):
        if leaf < symmetric: # permutation : une seule fois, au plus tôt
            tampon = s[leaf]
            s[leaf] = s[oe_first]
            s[oe_first] = tampon
        return
    
    half_N = N >> 1 # <=> half_N = N // 2
    # appel pair, b = 0
    TFD_rec_entrelacement_parametres(s, leaf,        oe_first,      step << 1, deepness+1, symmetric,                   half_N, d) 
    # appel impair, b = 1
    TFD_rec_entrelacement_parametres(s, leaf+half_N, oe_first+step, step << 1, deepness+1, symmetric + (1 << deepness), half_N, d)
    
    for n in range(half_N):
        factor = np.exp(d * 2j * np.pi * n / N)
        tfp_n = s[leaf+n]
        tfi_n = s[leaf + half_N + n]
        # (a1) tf[n] = tfp[n] + factor * tfi[n]  
        s[leaf+n] = tfp_n + factor * tfi_n
        # (a2) tf[n+N/2] = tfp[n] - factor * tfi[n] 
        s[leaf + half_N + n] = tfp_n - factor * tfi_n

# s : signal a transformer (de taille N = 2^k), d : direction de la transformation (-1 ou 1)
def TFD(s,d):
    N = len(s)
    TFD_rec_entrelacement_parametres(s,0,0,1,0,0,N,d)
    #normalisation
    np.divide(s,np.sqrt(N),s)


# retire les composantes dont le module est < threshold
def filtering(s, threshold):
    N = len(s)
    for i in range(N):
        if np.abs(s[i]) < threshold:
            s[i] = 0+0j  


# exemples de signaux à transformer pour tests

# crée une courbe de Gauss avec ordonnées complexes
# (mais de parties imaginaires nulles)
def signal_gaussien(vecteur_temps, moy, ecart_type): 
    s = np.exp(- ((vecteur_temps -moy)/ecart_type)**2)
    return s+0j

# mélange d'un cos, d'un sin + bruit
def signal_bruite(N):
    t = np.arange(N)
    w = 2 * np.pi / N
    s = 3 * np.cos(2*w*t)  + 0.5 * np.sin(10*w*t) + random.randint(-6,6)
    return s+0j



def test_TFD(p): 

    global cout
    
    print("début démo ...")
    
    N = 2**p 
    
    # vecteur temps
    t = np.arange(N)
    
    # calcul du signal 1D a tranformer  
    s = signal_gaussien(t, N/5, N/(5*3))
    #s = signal_bruite(N)
    
    print("taille du signal : ", N)
   
    
    # dessin du signal s (partie réelle)
    plt.plot(t, s.real,"-r",label="signal initial")
    
    # transformation (direction d = -1)
    TFD(s,-1)
    
    # filtrage: élimination de composantes dont l'amplitude est sous le paramètre
    filtering(s,0.5)
    
    # transformation inverse (direction d = 1)
    TFD(s, 1)
    
    print("fin de la démo !")
   
    # dessin du signal s reconstruit (partie réelle)
    plt.plot(t, s.real,"-b",label="signal rebuilt")
    plt.legend(loc="upper right")
    plt.show()
    
test_TFD(10)


