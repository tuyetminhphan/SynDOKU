rule [
   ruleID "TKL"

   left [
      edge [ source 1 target 2 label "=" ]     # acceptor aldehyde C=O
      edge [ source 9 target 11 label "-" ]    # donor C-C bond cleaved
      edge [ source 11 target 13 label "-" ]   # terminal alcohol C-O
      edge [ source 13 target 14 label "-" ]   # terminal alcohol O-H
   ]

   context [
      node [ id 1 label "C" ]    # acceptor aldehyde carbon
      node [ id 2 label "O" ]    # acceptor aldehyde oxygen
      node [ id 3 label "H" ]    # acceptor aldehyde H

      node [ id 4 label "C" ]    # transferred C1, HO-CH2
      node [ id 5 label "O" ]
      node [ id 6 label "H" ]
      node [ id 7 label "H" ]
      node [ id 8 label "H" ]

      node [ id 9 label "C" ]    # transferred C2 carbonyl
      node [ id 10 label "O" ]

      node [ id 11 label "C" ]   # leaving carbon, becomes aldehyde
      node [ id 12 label "H" ]
      node [ id 13 label "O" ]
      node [ id 14 label "H" ]   # transferred to acceptor O

      edge [ source 1 target 3 label "-" ]

      edge [ source 4 target 5 label "-" ]
      edge [ source 5 target 6 label "-" ]
      edge [ source 4 target 7 label "-" ]
      edge [ source 4 target 8 label "-" ]

      edge [ source 4 target 9 label "-" ]
      edge [ source 9 target 10 label "=" ]

      edge [ source 11 target 12 label "-" ]
   ]

   right [
      edge [ source 1 target 2 label "-" ]     # acceptor becomes alcohol
      edge [ source 2 target 14 label "-" ]    # transferred H
      edge [ source 9 target 1 label "-" ]     # new C-C bond to acceptor
      edge [ source 11 target 13 label "=" ]   # leaving fragment becomes aldehyde
   ]
]
