rule [
   ruleID "PHL"

   left [
      edge [ source 2 target 3 label "-" ]   # ester O-P
      edge [ source 7 target 8 label "-" ]   # water O-H, transferred to ester O
   ]

   context [
      node [ id 1 label "C" ]   # R carbon attached to ester oxygen
      node [ id 2 label "O" ]   # ester oxygen
      node [ id 3 label "P" ]   # phosphate P

      node [ id 4 label "O" ]   # P=O
      node [ id 5 label "O" ]   # P-OH
      node [ id 6 label "H" ]

      node [ id 7 label "O" ]   # water oxygen, becomes phosphate OH
      node [ id 8 label "H" ]   # transferred H
      node [ id 9 label "O" ]   # P-OH
      node [ id 10 label "H" ]
      node [ id 11 label "H" ]  # second water H retained on O7

      edge [ source 1 target 2 label "-" ]

      edge [ source 3 target 4 label "=" ]
      edge [ source 3 target 5 label "-" ]
      edge [ source 5 target 6 label "-" ]
      edge [ source 3 target 9 label "-" ]
      edge [ source 9 target 10 label "-" ]

      edge [ source 7 target 11 label "-" ]
   ]

   right [
      edge [ source 2 target 8 label "-" ]   # R-OH
      edge [ source 3 target 7 label "-" ]   # phosphate-OH from water oxygen
   ]
]
