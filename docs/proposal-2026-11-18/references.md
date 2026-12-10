# References — 先導提案與方法依據

這份清單只包含**已發表、可查證**的文獻。簡報內以 author–year 標示；完整
書目與 DOI 在這裡，PPTX 第 15 頁的備忘稿也同步收錄。

最後查核日期：2026-12-10（新增第 22–27 條：共形預測、jackknife+、二項區間、bootstrap 與 ensemble/GA 選擇）。

## A. 影像步態與姿勢估計

1. **Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021).**
   OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity
   Fields. *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
   43(1), 172–186. https://doi.org/10.1109/TPAMI.2019.2929257

2. **Fang, H.-S., Li, J., Tang, H., Xu, C., Zhu, H., Xiu, Y., Li, Y.-L., &
   Lu, C. (2023).** AlphaPose: Whole-Body Regional Multi-Person Pose
   Estimation and Tracking in Real-Time. *IEEE Transactions on Pattern
   Analysis and Machine Intelligence*, 45(6), 7157–7173.
   https://doi.org/10.1109/TPAMI.2022.3222784

3. **Wu, Y., Kirillov, A., Massa, F., Lo, W.-Y., & Girshick, R. (2019).**
   Detectron2. https://github.com/facebookresearch/detectron2

4. **Stenum, J., Rossi, C., & Roemmich, R. T. (2021).** Two-dimensional
   video-based analysis of human gait using pose estimation. *PLOS
   Computational Biology*, 17(4), e1008935.
   https://doi.org/10.1371/journal.pcbi.1008935

5. **Michelini, A., Eshraghi, A., & Andrysek, J. (2020).** Two-dimensional
   video gait analysis: A systematic review of reliability, validity, and best
   practice considerations. *Prosthetics and Orthotics International*, 44(4),
   245–262. https://doi.org/10.1177/0309364620921290

6. **Needham, L., Evans, M., Cosker, D. P., Wade, L., McGuigan, M. P.,
   Bilzon, J. L., & Colyer, S. L. (2021).** The accuracy of several pose
   estimation methods for 3D joint centre localisation. *Scientific Reports*,
   11, 20673. https://doi.org/10.1038/s41598-021-00212-x

7. **Wade, L., Needham, L., McGuigan, P., & Bilzon, J. (2022).** Applications
   and limitations of current markerless motion capture methods for clinical
   gait biomechanics. *PeerJ*, 10, e12995.
   https://doi.org/10.7717/peerj.12995

8. **Mehdizadeh, S., Nabavi, H., Sabo, A., Arora, T., Iaboni, A., & Taati, B.
   (2022).** The Toronto Older Adults Gait Archive: video and 3D inertial
   motion capture data of older adults' walking. *Scientific Data*, 9, 398.
   https://doi.org/10.1038/s41597-022-01495-z

9. **Ng, K.-D., et al. (2020).** Measuring Gait Variables Using Computer
   Vision to Assess Mobility and Fall Risk in Older Adults With Dementia.
   *IEEE Journal of Translational Engineering in Health and Medicine*, 8,
   2100609. https://doi.org/10.1109/JTEHM.2020.2998326

10. **Zafra-Palma, J., Marín-Jiménez, N., Castro-Piñero, J., Cuenca-García, M.,
    Muñoz-Salinas, R., & Marín-Jiménez, M. J. (2025).** Health & Gait: a
    dataset for gait-based analysis. *Scientific Data*, 12, 44.
    https://doi.org/10.1038/s41597-024-04327-4

## B. 不確定性、選擇性預測與融合

11. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On
    Calibration of Modern Neural Networks. *Proceedings of the 34th
    International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330.
    https://proceedings.mlr.press/v70/guo17a.html

12. **Geifman, Y., & El-Yaniv, R. (2017).** Selective Classification for Deep
    Neural Networks. *Advances in Neural Information Processing Systems
    (NeurIPS)*, 30. https://arxiv.org/abs/1705.08500

13. **Angelopoulos, A. N., & Bates, S. (2021).** A Gentle Introduction to
    Conformal Prediction and Distribution-Free Uncertainty Quantification.
    arXiv:2107.07511. https://arxiv.org/abs/2107.07511

14. **Kuncheva, L. I., & Whitaker, C. J. (2003).** Measures of Diversity in
    Classifier Ensembles and Their Relationship with the Ensemble Accuracy.
    *Machine Learning*, 51(2), 181–207.
    https://doi.org/10.1023/A:1022859003006

## C. 步態事件、壓力測試與外部驗證

15. **Zeni, J. A., Richards, J. G., & Higginson, J. S. (2008).** Two simple
    methods for determining gait events during treadmill and overground
    walking using kinematic data. *Gait & Posture*, 27(4), 710–714.
    https://doi.org/10.1016/j.gaitpost.2007.07.007

16. **Ghoussayni, S., Stevens, C., Durham, S., & Ewins, D. (2004).**
    Assessment and validation of a simple automated method for the detection
    of gait events and intervals. *Gait & Posture*, 20(3), 266–272.
    https://doi.org/10.1016/j.gaitpost.2003.10.001

17. **Hendrycks, D., & Dietterich, T. (2019).** Benchmarking Neural Network
    Robustness to Common Corruptions and Perturbations. *International
    Conference on Learning Representations (ICLR)*.
    https://arxiv.org/abs/1903.12261

18. **Steyerberg, E. W., & Vergouwe, Y. (2014).** Towards better clinical
    prediction models: seven steps for development and an ABCD for validation.
    *European Heart Journal*, 35(29), 1925–1931.
    https://doi.org/10.1093/eurheartj/ehu207

## D. 臨床背景與光流

19. **Studenski, S., Perera, S., Patel, K., et al. (2011).** Gait speed and
    survival in older adults. *JAMA*, 305(1), 50–58.
    https://doi.org/10.1001/jama.2010.1923

20. **Sun, Y., Hare, J. S., & Nixon, M. S. (2018).** Detecting heel strikes for
    gait analysis through acceleration flow. *IET Computer Vision*, 12(5),
    686–692. https://doi.org/10.1049/iet-cvi.2017.0429

21. **Tang, Y., Li, Z., Tian, H., Ding, J., & Lin, B. (2019).** Detecting
    Toe-Off Events Utilizing a Vision-Based Method. *Entropy*, 21(4), 329.
    https://doi.org/10.3390/e21040329

## E. 共形校準、bootstrap 與 ensemble 選擇（cadence-calibration 新增）

22. **Vovk, V., Gammerman, A., & Shafer, G. (2005).** *Algorithmic Learning in a
    Random World*. Springer.

23. **Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).**
    Predictive inference with the jackknife+. *Annals of Statistics*, 49(1),
    486–507. https://doi.org/10.1214/20-AOS1965

24. **Clopper, C. J., & Pearson, E. S. (1934).** The use of confidence or
    fiducial limits illustrated in the case of the binomial. *Biometrika*,
    26(4), 404–413. https://doi.org/10.1093/biomet/26.4.404

25. **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the
    Bootstrap*. Chapman & Hall/CRC.

26. **Caruana, R., Nicolescu, R., Gener, Y., & Schaffer, C. (2004).** Model
    selection using ensemble averaging. In F. Esposito et al. (Ed.),
    *Machine Learning: ECML 2004* (pp. 76–87). Springer, Lecture Notes in
    Computer Science, 3176.

27. **Holland, J. H. (1975).** *Adaptation in Natural and Artificial
    Systems*. University of Michigan Press.

## 使用邊界

- 這些文獻支持「方法可行、設計有先例」，**不支持**本先導的結果。
- 本先導的每個數字仍以 `results/internal.json` 為唯一來源。
- 未執行的工作（TOAGA 壓力測試、Health&Gait 外部驗證、光流補位）在簡報
  第 17–18 頁與 `.scratch/proposal-rewrite/STATUS.md` 明確標記。
