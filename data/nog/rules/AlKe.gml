rule [
   ruleID "AlKe"

   left [
      edge [ source 1 target 2 label "=" ]   # aldehyde C=O
      edge [ source 4 target 5 label "-" ]   # alpha C-H
      edge [ source 4 target 6 label "-" ]   # alpha C-OH
      edge [ source 6 target 7 label "-" ]   # O-H
   ]

   context [
      node [ id 1 label "C" ]   # aldehyde carbon
      node [ id 2 label "O" ]   # aldehyde oxygen
      node [ id 3 label "H" ]   # aldehyde H

      node [ id 4 label "C" ]   # alpha carbon
      node [ id 5 label "H" ]   # alpha H
      node [ id 6 label "O" ]   # alpha hydroxyl O
      node [ id 7 label "H" ]   # alpha hydroxyl H

      edge [ source 1 target 3 label "-" ]
      edge [ source 1 target 4 label "-" ]
   ]

   right [
      edge [ source 1 target 2 label "-" ]   # C1-OH
      edge [ source 2 target 7 label "-" ]   # hydroxyl H transferred
      edge [ source 1 target 5 label "-" ]   # alpha H transferred to C1
      edge [ source 4 target 6 label "=" ]   # C2=O
   ]
]
