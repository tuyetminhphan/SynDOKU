rule [
   ruleID "PK"

   left [
      edge [ source 1 target 5 label "-" ]    # C-C bond cleaved
      edge [ source 1 target 3 label "-" ]    # left alcohol C-O
      edge [ source 3 target 4 label "-" ]    # left alcohol O-H
      edge [ source 7 target 9 label "-" ]    # right alcohol C-O
      edge [ source 12 target 13 label "-" ]  # phosphate O-H
   ]

   context [
      node [ id 1 label "C" ]    # left alpha carbon, becomes aldehyde carbon
      node [ id 2 label "H" ]    # aldehyde H retained
      node [ id 3 label "O" ]    # left alcohol O, becomes aldehyde O
      node [ id 4 label "H" ]    # transferred to right carbon

      node [ id 5 label "C" ]    # keto carbon, becomes acyl phosphate carbonyl carbon
      node [ id 6 label "O" ]    # keto oxygen

      node [ id 7 label "C" ]    # right alpha carbon, becomes CH2
      node [ id 8 label "H" ]    # retained H
      node [ id 9 label "O" ]    # right alcohol O, becomes water
      node [ id 10 label "H" ]   # retained water H

      node [ id 11 label "P" ]
      node [ id 12 label "O" ]   # phosphate O forming acyl phosphate
      node [ id 13 label "H" ]   # transferred to water

      node [ id 14 label "O" ]   # P=O
      node [ id 15 label "O" ]   # P-OH
      node [ id 16 label "H" ]
      node [ id 17 label "O" ]   # P-OH
      node [ id 18 label "H" ]

      edge [ source 1 target 2 label "-" ]

      edge [ source 5 target 6 label "=" ]
      edge [ source 5 target 7 label "-" ]
      edge [ source 7 target 8 label "-" ]

      edge [ source 9 target 10 label "-" ]

      edge [ source 11 target 12 label "-" ]
      edge [ source 11 target 14 label "=" ]
      edge [ source 11 target 15 label "-" ]
      edge [ source 15 target 16 label "-" ]
      edge [ source 11 target 17 label "-" ]
      edge [ source 17 target 18 label "-" ]
   ]

   right [
      edge [ source 1 target 3 label "=" ]    # R-CHO
      edge [ source 7 target 4 label "-" ]    # right carbon gains H
      edge [ source 9 target 13 label "-" ]   # water second H
      edge [ source 5 target 12 label "-" ]   # acyl phosphate C-O-P
   ]
]
